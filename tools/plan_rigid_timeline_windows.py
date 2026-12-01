"""Repartition cached first-50 raw timelines; reuse exact source decisions.

This creates coverage worklists, not visual approval or retained allocations.
No image inference, asset lookup or reconstruction-quality gate is performed.
"""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_screening_state import read, write, sha, digest, reserve, capture_identity
from tools.source_track_policy import category_enabled, TEMPORAL_POLICY_PATH
from tools.raw_source_candidate_policy import size_rejection, reviewed_rejection
from tools.source_obstacle_policy import obstacle_source_block
from tools.vehicle_source_scale_policy import vehicle_scale_block
from tools.real_instance_identity import canonical_instance


def partition(frames, maximum_gap_us=200000):
    """Cover every input once, with 1..10 frames and a >=2 middle reference.

    Gaps bound proposal continuity only; they do not validate a sampling rate.
    Natural membership changes do not split a run. No long anchor is required.
    """
    windows, unused = [], []
    def divide(run):
        if not run:
            return
        eligible=[i for i,f in enumerate(run) if len(f['members'])>=2]
        if not eligible:
            unused.extend(dict(capture_id=f['capture_id'], reason='fewer_than_two_candidate_rigids_at_reference') for f in run)
            return
        midpoint=(run[0]['timestamp_us']+run[-1]['timestamp_us'])/2
        center=min(eligible, key=lambda i:(abs(run[i]['timestamp_us']-midpoint),-run[i]['quality_score']))
        chosen=None
        for length in range(min(10,len(run)),0,-1):
            for left in sorted({(length-1)//2,length//2}):
                start=center-left;end=start+length
                if start>=0 and end<=len(run):
                    chosen=(start,end);break
            if chosen:break
        start,end=chosen
        windows.append(dict(center_capture_id=run[center]['capture_id'],frames=run[start:end]))
        divide(run[:start]);divide(run[end:])
    run=[]
    for f in frames:
        if run and (f['timestamp_us']-run[-1]['timestamp_us']>maximum_gap_us or f.get('already_retained') or not f['members']):
            divide(run);run=[]
        if f.get('already_retained') or not f['members']:
            unused.append(dict(capture_id=f['capture_id'],reason='already_retained_reuse_output' if f.get('already_retained') else 'no_eligible_rigid_proposal'))
        else:
            run.append(f)
    divide(run)
    windows.sort(key=lambda w:w['frames'][0]['timestamp_us'])
    assigned=[f['capture_id'] for w in windows for f in w['frames']]+[u['capture_id'] for u in unused]
    if len(assigned)!=len(set(assigned)) or set(assigned)!={f['capture_id'] for f in frames}:
        raise ValueError('Timeline coverage is incomplete or duplicated')
    return windows,unused


def existing_view_decisions(full):
    result={}
    path=full/'cohort01/temporal_review/member_reviews.json'
    for review in read(path)['reviews']:
        for frame in review['frames']:
            for member in frame['proposed_members_reviewed']:
                if not category_enabled(member['category'],'rigid'):continue
                key=(review['scene'],member['instance_token'],member['reviewed_view']['sample_data_token'])
                decision=bool(member['source_visible_acceptable'])
                if key in result and result[key] != decision:
                    result[key]=False  # Conflicting prior evidence is not an automatic acceptance.
                else:result[key]=decision
    return result,path


def plan(full,output):
    full,output=Path(full).resolve(),Path(output).resolve()
    scope=read(full.parent/'batch50/scope.json')['scenes']
    ledger_path=full/'retained_times_ledger.json';ledger=read(ledger_path)
    retained={capture_identity(f) for c in ledger['clips'] for f in c['captures']}
    decisions,decisions_path=existing_view_decisions(full)
    current_policy=read(TEMPORAL_POLICY_PATH)
    contract=read(full.parents[2]/'execution_contract.json')
    if set(scope)&set(contract['excluded_scenes']):raise ValueError('Excluded scene in fixed scope')
    deferred={r['instance_token'] for r in read(full.parent/'deferred_objects.json')['objects']}
    inputs={str(p):sha(p) for p in [ledger_path,decisions_path,TEMPORAL_POLICY_PATH,
        ROOT/'policies/raw_source_candidate_policy.json',ROOT/'policies/raw_source_demo_feedback.json',
        ROOT/'policies/object_time_exclusions.json',ROOT/'policies/raw_source_large_vehicle_policy.json']}
    signature=digest(dict(inputs=inputs,code=sha(__file__),scope=scope))
    status_path=output/'summary.json'
    if status_path.exists():
        saved=read(status_path)
        if saved['signature']!=signature:raise ValueError('Use a new worklist directory for changed inputs')
        if all(sha(p['path'])==p['sha256'] for p in saved['scene_outputs']):return saved
        raise ValueError('Existing worklist content changed')
    reserve(output);output.mkdir(parents=True,exist_ok=True)
    summaries=[];scene_outputs=[];queue=[]
    for scene in scope:
        raw_path=full/'scenes'/scene/'raw_full_timeline.json.gz'
        raw_hash=sha(raw_path)
        scan=read(raw_path.parent/'scan.json')
        if scan['file_sha256']!=raw_hash:raise ValueError('Cached raw timeline changed: '+scene)
        with gzip.open(raw_path,'rt') as handle:raw=json.load(handle)
        frames=[];reasons=Counter()
        for capture in raw['captures']:
            members=[];holds=[];seen=set()
            for member in capture['members']:
                token=member['instance_token'];category=member['category']
                if not category_enabled(category,'rigid'):continue
                physical=canonical_instance(token)
                if physical in seen:continue
                seen.add(physical)
                best=member['selected_view']
                block=vehicle_scale_block(full,token,category,best.get('size_wlh_m')) or obstacle_source_block(token,category)
                reason=('previous_object_deferral_no_repair' if token in deferred else
                        (block.get('decision') or block.get('status')) if block else None)
                views=[]
                for v in member.get('source_views',[best]):
                    rejected=size_rejection(category,v['bbox_xyxy']) or reviewed_rejection(scene,token,v['sample_token'],v['sample_data_token'])
                    previous=decisions.get((scene,token,v['sample_data_token']))
                    if not rejected and previous is not False:views.append(v)
                if reason or not views:
                    reason=reason or 'all_proposed_views_fail_size_or_exact_source_decision'
                    holds.append(dict(instance_token=token,reason=reason));reasons[reason]+=1;continue
                view=max(views,key=lambda v:(decisions.get((scene,token,v['sample_data_token'])) is True,v['score']))
                members.append(dict(instance_token=token,physical_instance_token=physical,category=category,
                    selected_view={k:view[k] for k in ('camera','source','sample_data_token','timestamp_us','bbox_xyxy','annotation_token')},
                    exact_view_previously_accepted=decisions.get((scene,token,view['sample_data_token'])) is True,
                    quality_score=min(float(view['score'])/20000,2)))
            frame=dict(scene=scene,capture_group_key=capture['capture_group_key'],timestamp_us=capture['anchor_timestamp_us'],
                exposures=capture['exposures'],members=members,holds=holds,
                quality_score=sum(m['quality_score'] for m in members))
            frame['capture_id']=capture_identity(frame);frame['already_retained']=frame['capture_id'] in retained
            frames.append(frame)
        frames.sort(key=lambda f:f['timestamp_us'])
        windows,unused=partition(frames)
        previous=None;episode=None
        for i,w in enumerate(windows):
            first=w['frames'][0];last=w['frames'][-1]
            if previous is None or first['timestamp_us']-previous>200000:
                episode=f"{scene}:process:{first['timestamp_us']}"
            previous=last['timestamp_us']
            w.update(window_id=f'{scene}_W{i+1:04d}',episode_id=episode,temporal_contract_version=2,
                source_track='rigid',sampling_status='native_exposure_proposal_not_validated_rate',
                final_membership_approved=False,retained_times_assigned=False,
                over_six_quality_recheck=any(len(f['members'])>6 for f in w['frames']))
            queue.append(dict(scene=scene,window_id=w['window_id'],episode_id=episode,captures=len(w['frames']),
                exact_previously_accepted_views=sum(m['exact_view_previously_accepted'] for f in w['frames'] for m in f['members']),
                proposed_object_times=sum(len(f['members']) for f in w['frames']),
                scene_worklist=str(output/'scenes'/f'{scene}.json.gz')))
        payload=dict(scene=scene,raw_source=dict(path=str(raw_path),sha256=raw_hash),policy=current_policy,
            windows=windows,unselected_captures=unused,complete_scene_screening=False,asset_lookup_used=False,
            coverage_basis='Every cached physical capture assigned once to a proposal or explicit disposition; quality review remains separate')
        path=output/'scenes'/f'{scene}.json.gz';path.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(path,'wt') as handle:json.dump(payload,handle,separators=(',',':'))
        scene_outputs.append(dict(path=str(path),sha256=sha(path)))
        summaries.append(dict(scene=scene,total_captures=len(frames),windows=len(windows),
            candidate_captures=sum(len(w['frames']) for w in windows),
            already_retained=sum(f['already_retained'] for f in frames),
            other_dispositions=sum(u['reason']!='already_retained_reuse_output' for u in unused),
            exact_accepted_object_views=sum(m['exact_view_previously_accepted'] for f in frames for m in f['members']),
            held_object_times=sum(reasons.values()),hold_reasons=dict(reasons),full_scene_screening_complete=False))
        print(json.dumps(summaries[-1]),flush=True)
    write(output/'windows.json',queue)
    with (output/'scenes.csv').open('w') as handle:
        fields=['scene','total_captures','windows','candidate_captures','already_retained','other_dispositions','exact_accepted_object_views','held_object_times','full_scene_screening_complete']
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(summaries)
    result=dict(signature=signature,inputs=inputs,scenes=len(summaries),scene_outputs=scene_outputs,scene_summaries=summaries,
        total_captures=sum(s['total_captures'] for s in summaries),proposed_windows=len(queue),
        proposed_capture_times=sum(s['candidate_captures'] for s in summaries),
        reused_retained_capture_times=sum(s['already_retained'] for s in summaries),
        prior_exact_source_decisions_reused=len(decisions),asset_lookup_used_for_selection=False,
        full_scene_screening_complete=False,status='cached_raw_timeline_repartitioned_quality_worklist_ready')
    write(status_path,result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=plan(args.full,args.output)
    print(json.dumps({k:result[k] for k in ('scenes','total_captures','proposed_windows','proposed_capture_times','status')}))
