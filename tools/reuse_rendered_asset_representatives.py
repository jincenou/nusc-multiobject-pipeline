"""Reuse an already rendered, version-matching exposure for unreviewed assets."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2)+'\n')


def build(packages, render_roots, output, excluded_instances):
    packages=packages.resolve();render_roots=[r.resolve() for r in render_roots];output=output.resolve()
    assert not output.exists(), 'Use a new immutable review snapshot.'
    pending={r['scene']:r['assets'] for r in read(packages/'ready_queue.json')['awaiting_representatives']}
    package_rows={r['scene']:r for r in read(packages/'queue.json')['scenes']}
    jobs=[];missing=[];selected=[]
    for scene,requested in sorted(pending.items()):
        source=Path(package_rows[scene]['manifest'])
        assert sha(source)==package_rows[scene]['manifest_sha256']
        spec=read(source);planned={}
        wanted={(r['asset_id'],r['instance_token']) for r in requested}
        for index,bundle in enumerate(spec['bundles']):
            for member in bundle['members']:
                plan=read(member['plan']);key=(plan['asset_id'],plan['instance_token'])
                if key in wanted:
                    planned[(key[1],sha(member['plan']))]=(index,member['kind'],key[0],plan)
        best={}
        for root in render_roots:
            for file in (root/'scenes'/scene/'pilot/groups').glob('*/audit.json'):
                audit=read(file)
                if audit.get('signal',{}).get('disposition')!='keep':
                    continue
                if any((scene,t) in excluded_instances for t in audit['instance_tokens']):
                    continue
                for token,item in audit['recipe']['members'].items():
                    candidate=planned.get((token,item['plan_sha256']))
                    if not candidate:
                        continue
                    index,kind,asset_id,plan=candidate
                    sig=sorted([r['camera'],r['sample_data_token'],r['timestamp_us']] for r in plan['rows'])
                    assert sig==sorted(audit['recipe']['exposures'])
                    views=[v for view in audit['views'] for v in view['object_visibility'] if v['instance_token']==token]
                    eligible=[v for v in views if kind=='human' or
                              (v['visible_pixels']>=1000 and v['alpha_mass']>=500 and v.get('visible_fraction',0)>=.15)]
                    if not eligible:
                        continue
                    score=max(v['visible_pixels'] for v in eligible)
                    key=(asset_id,token)
                    if key not in best or score>best[key]['score']:
                        best[key]=dict(index=index,kind=kind,asset_id=asset_id,token=token,
                                       audit=str(file),audit_sha256=sha(file),score=score)
        for asset_id,token in sorted(wanted-best.keys()):
            missing.append(dict(scene=scene,asset_id=asset_id,instance_token=token))
        if not best:
            continue
        folder=output/'scenes'/scene
        used=sorted({v['index'] for v in best.values()})
        pilot_spec=dict(spec,bundles=[spec['bundles'][i] for i in used])
        write(folder/'manifest.json',pilot_spec)
        requests=[]
        for v in best.values():
            requests.append(dict(kind=v['kind'],asset_id=v['asset_id'],instance_token=v['token'],
                bundle_index=v['index'],source_distance_us=None,reused_actual_capture=True,
                audit=v['audit'],audit_sha256=v['audit_sha256']))
            target=folder/'pilot/groups'/Path(v['audit']).parent.name
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                target.symlink_to(Path(v['audit']).parent,target_is_directory=True)
            selected.append(dict(scene=scene,**v))
        write(folder/'selection.json',dict(source_manifest=str(source),source_manifest_sha256=sha(source),
            requested_new_assets=requests,groups=len(used),new_asset_generation=False,
            purpose='Existing version-matching real captures reused; no new render, no retiming. Requested source-nearest capture may differ.'))
        jobs.append(dict(scene=scene,manifest=str(folder/'manifest.json'),groups=len(used),requested_assets=len(requests),gpu=0))
    write(output/'queue.json',dict(jobs=jobs,review_only=True,new_asset_generation=False,
        policy='Do not submit this queue for rendering: it indexes existing finished audits only.'))
    write(output/'selection.json',dict(selected=selected,unresolved=missing,scope='Exact plan hashes and six exposure identities matched. Visual review still required.'))
    return dict(assets=len(selected),scenes=len(jobs),remaining=len(missing))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--packages',type=Path,required=True)
    p.add_argument('--render-roots',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--exclusions',type=Path,required=True);a=p.parse_args()
    rules=read(a.exclusions)['asset_exclusions'];held={(r['scene'],r['instance_token']) for r in rules}
    print(json.dumps(build(a.packages,a.render_roots,a.output,held)))
