"""Flatten terminal physical-object outcomes and recorded hold reasons on CPU."""
import argparse
from collections import Counter,defaultdict
import csv
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,sha,write
from tools.real_instance_identity import canonical_instance,identity_aliases
from tools.numbered_snapshots import latest_numbered_file


def build(fresh,coverage,output):
    assert not output.exists(),'Use a new immutable ledger directory'
    aliases=identity_aliases();physical=lambda t:canonical_instance(t,aliases)
    digest=lru_cache(None)(sha);load=lru_cache(None)(read)
    ref=lambda p:dict(path=str(p),sha256=digest(str(p)))
    def checked(link):
        assert digest(str(link['path']))==link['sha256'],'Evidence changed: '+str(link['path'])
        return load(str(link['path']))
    cov=read(coverage/'summary.json');assert cov['remaining_object_execution']==0 and not cov['integrity_errors']
    objects_ref=cov['objects'];assert digest(objects_ref['path'])==objects_ref['sha256']
    objects=json.loads(gzip.decompress(Path(objects_ref['path']).read_bytes()))['objects']
    admission=latest_numbered_file(fresh,'automatic_capture_admission','summary.json')
    snapshot_ref=read(admission)['snapshot'];snapshot=checked(snapshot_ref)
    indexed={key:{physical(t):r for t,r in snapshot[key].items()} for key in ['source_held','geometry_held','generation_failed','binding_failed','issues']}
    bindings=defaultdict(list)
    for token,row in snapshot['bound'].items():bindings[physical(token)].append(row)
    masks=defaultdict(list)
    # Only follow the input preparation's recorded source/mask metadata. Never
    # inspect an old asset library, old 3D payload, or unrelated review directory.
    inputs=read(fresh/'inputs_v1/summary.json')
    for link in inputs['mask_hint_packages']:
        for row in checked(link)['objects']:
            for issue in row.get('prior_mask_issues',[]):
                proof={k:issue[k] for k in ['path','sha256']};checked(proof)
                masks[physical(row['instance_token'])].append(dict(review=issue['review'],evidence=proof))
    override=Path(inputs['mask_hint_packages'][0]['path']).parent/'mask_execution_overrides_v4.json'
    if override.exists():
        for row in read(override)['objects']:
            if row['state'].startswith('defer_'):
                proof=dict(path=row['review_file'],sha256=row['review_sha256']);checked(proof)
                masks[physical(row['instance_token'])].append(dict(review=row,evidence=proof,override=ref(override)))
    for path in sorted(fresh.glob('source_masks_batch*/mask_auto_checks/mask_reviews.json')):
        for row in read(path):
            if row['decision']!='accept_for_generation':masks[physical(row['instance_token'])].append(dict(review=row,evidence=ref(path)))
    records=[];missing=[];reasons_count=Counter()
    for obj in objects:
        token=obj['physical_instance_token'];stage=obj['execution_stage'];reasons=[];evidence=[];details={}
        if stage=='bound_available_for_capture_selection':
            rows=bindings[token];assert rows
            reasons=['fresh_asset_bound_for_supported_captures'];details['official_bindings']=rows
            for row in rows:
                for k in ['package','prior_plan']:
                    assert digest(row[k])==row[k+'_sha256'];evidence.append(dict(path=row[k],sha256=row[k+'_sha256']))
        elif stage=='held_source_input':
            row=indexed['source_held'][token];checked(row['evidence']);evidence=[row['evidence']]
            details=row['outcome'];reasons=[details['reason']]+[reason for trial in details.get('trials',[]) for reason in trial.get('reasons',[])]
        elif stage=='held_source_mask':
            details={'recorded_mask_decisions':masks[token]}
            for row in masks[token]:
                r=row['review'];evidence.append(row['evidence'])
                reasons.extend(str(r[k]) for k in ['reason','note'] if r.get(k))
                reasons.extend(reason for v in r.get('views',[]) for reason in v.get('reasons',[]))
            if not masks[token] or not reasons:missing.append(dict(token=token,stage=stage))
        elif stage in ['held_geometry_check','held_generation_failure','held_binding_failure']:
            key={'held_geometry_check':'geometry_held','held_generation_failure':'generation_failed','held_binding_failure':'binding_failed'}[stage]
            row=indexed[key][token];checked(row['evidence']);evidence=[row['evidence']];details=row['outcome']
            if stage=='held_generation_failure':
                failed={k:r for k,r in details['stages'].items() if r.get('status')=='failed'};assert failed
                details=dict(item_index=details['item_index'],obj_id=details['obj_id'],failed_stages=failed)
                reasons=[k+': '+str(v.get('error',v.get('reason','Recorded failed stage'))) for k,v in failed.items()]
            elif stage=='held_binding_failure':
                rejection=Path(row['evidence']['path']).parent/details['instance_token']/'rejection.json'
                if rejection.exists():
                    details=dict(details,placement_rejection=read(rejection));evidence.append(ref(rejection));reasons=[details['placement_rejection']['reason']]
                else:reasons=[details.get('error_type','binding_error')+': '+details.get('error','')]
            else:reasons=details.get('reasons') or [details.get('note',details['decision'])]
        elif stage=='held_explicit_sample_issue':
            details=indexed['issues'][token]
            for row in details['reasons']:
                checked(row['evidence']);reasons.append(row['reason']);evidence.append(row['evidence'])
        elif stage=='packaged_native_support_unavailable':
            assert obj['native_supported_captures']==0 and obj['package']
            checked(obj['package']);evidence=[obj['package'],snapshot['native_readiness']]
            reasons=['No supported native deletion/replacement actor in the currently verified fixed-scope model and capture set.']
            details=dict(asset_quality_failure=False,asset_package_retained=True,scope='Verified native support snapshot only; not a claim about every possible model.')
        else:raise ValueError('Nonterminal or unknown object stage: '+stage)
        reasons=sorted(set(reasons));assert reasons or stage=='held_source_mask'
        evidence=list({(e['path'],e['sha256']):e for e in evidence}.values())
        reasons_count.update((stage,r) for r in reasons)
        records.append(dict(physical_instance_token=token,official_identities=obj['official_bindings'],categories=obj['categories'],
            stage=stage,usable_for_current_capture_selection=stage=='bound_available_for_capture_selection',
            reasons=reasons,evidence=evidence,details=details,package=obj['package'],generation_input=obj['generation_input']))
    assert not missing,'Missing recorded mask reasons: '+json.dumps(missing)
    checked(snapshot['native_readiness'])
    counts=Counter(r['stage'] for r in records)
    assert counts==cov['object_execution_stages'] and len(records)==len({r['physical_instance_token'] for r in records})==2282
    output.mkdir(parents=True)
    (output/'objects.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    holds=[r for r in records if not r['usable_for_current_capture_selection']]
    with (output/'holds.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        fields=['physical_instance_token','official_identities','categories','stage','reasons','evidence','package']
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for r in holds:writer.writerow({k:json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],(dict,list)) else r[k] for k in fields})
    result=dict(created=time.time(),objects=len(records),usable_physical_assets=counts['bound_available_for_capture_selection'],
        held_objects=len(holds),stage_counts=dict(counts),coverage=ref(coverage/'summary.json'),admission=ref(admission),
        execution_snapshot=snapshot_ref,identity_policy=ref(ROOT/'policies/raw_instance_identity_aliases.json'),
        object_records=ref(output/'objects.jsonl'),holds_table=ref(output/'holds.csv'),
        all_hold_reasons_traceable=True,source_mask_metadata_reused_without_3d_asset_audit=True,
        image_inspection_performed=False,gpu_work_performed=False,remaining_object_execution=0,
        capture_production_completion_claimed=False,
        reason_frequencies=[dict(stage=s,reason=r,objects=n) for (s,r),n in sorted(reasons_count.items())])
    write(output/'summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['reason_frequencies','execution_snapshot','identity_policy','coverage','admission','object_records','holds_table']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['fresh','coverage','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();build(a.fresh.resolve(),a.coverage.resolve(),a.output.resolve())
