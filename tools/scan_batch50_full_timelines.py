"""Account for every real six-camera capture in the fixed first-50 scope.

Reuses verified keyframe proposal scans and scans intervening real exposures.
Outputs remain proposals: box size is an upper bound, not visual approval.
No asset inventory or VLM participates in raw opportunity selection.
"""
import argparse
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from capture_groups import build_capture_groups
from tools.build_raw_multiobject_demo import load_scene, project, RAW, CAMERAS, ROOT
from tools.scan_raw_multiobject_scope import VIEW_FIELDS, signature
from tools.source_screening_state import read, write, sha, digest, reserve
from tools.source_track_policy import category_enabled, policy as track_policy


def scan_scene(root, record):
    root=Path(root);out=root/'full_timelines/scenes'/record['scene'];reserve(out)
    prior_path=root.parent/'scope_scan_v1/scenes'/record['scene']/'scan.json'
    prior=read(prior_path)
    current_signature=signature(record)
    if current_signature!=prior['signature']:
        raise ValueError('Keyframe scan inputs changed; requires explicit refresh, not blind reuse')
    count_policy=read(root/'batch50/object_count_policy.json')
    count_policy=dict(count_policy, minimum_qualified_objects_at_reference=track_policy()['minimum_rigid_objects_at_reference'])
    fingerprint=digest(dict(raw_signature=current_signature,scanner=sha(__file__),
        capture_groups=sha(ROOT/'capture_groups.py'),count_policy=count_policy))
    status=out/'scan.json'
    if status.exists():
        saved=read(status)
        if saved.get('fingerprint')==fingerprint and sha(saved['file'])==saved['file_sha256']:
            return saved
    with gzip.open(prior['file'],'rt') as f:old=json.load(f)
    old_by_key={r['sample_token']:r for r in old['centers']}
    scene=load_scene(record['scene'])
    active_track=track_policy()['active_source_track']
    tracks={t:track for t,track in scene['tracks'].items()
            if category_enabled(scene['idx']['category'][scene['idx']['instance'][t]['category_token']]['name'], active_track)}
    rows={sd['token']:dict(sd,channel=c) for c in CAMERAS for sd in scene['frames'][c]}
    missing=[r['token'] for r in rows.values() if not (RAW/r['filename']).is_file()]
    images=[RAW/r['filename'] for r in rows.values() if r['token'] not in set(missing)]
    official={s:{c:v['token'] for c,v in g.items()} for s,g in scene['groups'].items() if set(g)==set(CAMERAS)}
    # Capture grouping requires complete official groups. An incomplete group
    # is accounted for separately and cannot be silently synthesized.
    usable_rows={t:r for t,r in rows.items() if not r['is_key_frame'] or r['sample_token'] in official}
    groups,descriptions=build_capture_groups(usable_rows,images,official)
    deferred={o['instance_token'] for o in read(root/'deferred_objects.json')['objects']}
    track_times={t:[scene['idx']['sample'][a['sample_token']]['timestamp'] for a in track]
                 for t,track in tracks.items()}
    captures=[];observations={}
    for key in sorted(groups,key=lambda k:descriptions[k]['anchor_timestamp_us']):
        group=groups[key];desc=descriptions[key];anchor=desc['anchor_timestamp_us']
        if key in old_by_key:
            members=[m for m in old_by_key[key]['members'] if category_enabled(m['category'],active_track)];basis='reused_verified_keyframe_proposals'
        else:
            members=[];basis='interpolated_official_tracks_at_real_exposures'
            for token,track in tracks.items():
                times=track_times[token]
                # Only skip when no exposure can lie within official support.
                stamps=[rows[t]['timestamp'] for t in group.values()]
                if times[-1]<min(stamps) or times[0]>max(stamps):continue
                views=[]
                for c in CAMERAS:
                    sd=rows[group[c]];j=bisect_left(times,sd['timestamp'])
                    nearby=range(max(0,j-1),min(len(track),j+1))
                    ann=min((track[n] for n in nearby),key=lambda a:abs(scene['idx']['sample'][a['sample_token']]['timestamp']-sd['timestamp']))
                    v=project(scene,ann,sd,c)
                    if v:views.append({k:v[k] for k in VIEW_FIELDS if k in v})
                if views:
                    views.sort(key=lambda v:v['score'],reverse=True)
                    members.append(dict(instance_token=token,category=views[0]['category'],
                        selected_view=views[0],source_views=views))
        # Keep all raw proposals, including low-count captures and batch-held
        # objects. Their disposition is explicit rather than a dropped time.
        rigid=[m for m in members if not m['category'].startswith('human.')]
        active=[m for m in rigid if m['instance_token'] not in deferred]
        row=dict(capture_group_key=key,**desc,
            exposures=[dict(camera=c,sample_data_token=group[c],timestamp_us=rows[group[c]]['timestamp'],
                source=str(RAW/rows[group[c]]['filename'])) for c in CAMERAS],
            proposal_basis=basis,members=members,raw_rigid_count=len(rigid),
            human_intake_pending_count=len(members)-len(rigid),
            nondeferred_raw_rigid_count=len(active),
            reference_count_possible=len(active)>=count_policy['minimum_qualified_objects_at_reference'],
            over_six_quality_recheck_required=len(active)>count_policy['extra_quality_review_when_count_exceeds'],
            source_visual_review_complete=False,eligible_count=None)
        captures.append(row)
        for m in members:
            token=m['instance_token']
            info=observations.setdefault(token,dict(instance_token=token,category=m['category'],
                batch_deferred_without_repair=token in deferred,observations=[]))
            info['observations'].append(dict(capture_group_key=key,timestamp_us=anchor,
                selected_view=m['selected_view'],simultaneous_raw_rigid_count=len(active)))
    anchor_tokens={d['anchor_sample_data_token'] for d in descriptions.values()}
    unmatched=[dict(sample_data_token=r['token'],timestamp_us=r['timestamp'],
        reason='missing_source_image' if r['token'] in missing else
               'no_complete_physical_six_camera_group_within_alignment_limits')
        for r in scene['frames']['CAM_FRONT'] if r['token'] not in anchor_tokens]
    assert len(anchor_tokens)+len(unmatched)==len(scene['frames']['CAM_FRONT'])
    for info in observations.values():
        obs=info['observations'];episodes=[]
        for o in obs:
            if not episodes or o['timestamp_us']-episodes[-1][-1]['timestamp_us']>600000:episodes.append([])
            episodes[-1].append(o)
        info['episodes']=[dict(start_us=e[0]['timestamp_us'],end_us=e[-1]['timestamp_us'],
            captures=len(e),best_raw_view=max(e,key=lambda o:o['selected_view']['score'])) for e in episodes]
    out.mkdir(parents=True,exist_ok=True);path=out/'raw_full_timeline.json.gz';tmp=path.with_suffix('.writing')
    payload=dict(scene=record['scene'],fingerprint=fingerprint,metadata=str(scene['meta']),
        captures=captures,instances=list(observations.values()),unmatched_front_exposures=unmatched,
        missing_source_tokens=missing,count_policy=count_policy,asset_library_used_for_selection=False,
        source_visual_screening_complete=False,retained_times_assigned=False)
    with gzip.open(tmp,'wt') as f:json.dump(payload,f,ensure_ascii=False,separators=(',',':'))
    tmp.replace(path)
    result=dict(scene=record['scene'],fingerprint=fingerprint,file=str(path),file_sha256=sha(path),
        finished=time.time(),camera_exposure_counts={c:len(scene['frames'][c]) for c in CAMERAS},
        front_exposures_total=len(scene['frames']['CAM_FRONT']),complete_six_camera_captures=len(captures),
        unmatched_front_exposures=len(unmatched),missing_source_images=len(missing),
        reused_keyframe_captures=sum(c['proposal_basis']=='reused_verified_keyframe_proposals' for c in captures),
        at_least_three_nondeferred_rigid_proposal_captures=sum(c['nondeferred_raw_rigid_count']>=3 for c in captures),
        at_least_two_nondeferred_rigid_proposal_captures=sum(c['reference_count_possible'] for c in captures),
        over_six_proposal_captures=sum(c['over_six_quality_recheck_required'] for c in captures),
        unique_rigid_proposals=sum(not v['category'].startswith('human.') for v in observations.values()),
        unique_human_proposals=sum(v['category'].startswith('human.') for v in observations.values()),
        status='full_timeline_metadata_scan_complete_visual_review_pending',
        full_scene_screening_complete=False,asset_library_used_for_selection=False)
    write(status,result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--scenes',nargs='*');a=p.parse_args()
    root=a.root.resolve();scope=read(root/'batch50/scope.json');names=scope['scenes']
    if a.scenes:
        if not set(a.scenes)<=set(names):raise ValueError('Outside fixed first-50 scope')
        names=a.scenes
    records={r['scene']:r for r in read(root.parent/'scope_scan_v1/scope_manifest.json')['records']}
    contract=read(root.parent.parent/'execution_contract.json')
    if set(names)&set(contract['excluded_scenes']):raise ValueError('Excluded scene in batch')
    results=[];errors=[];out=root/'full_timelines';out.mkdir(parents=True,exist_ok=True)
    def progress():
        write(out/'progress.json',dict(pid=os.getpid(),updated=time.time(),requested_scenes=names,
            completed=len(results),errors=errors,results=results,full_scene_visual_screening_complete=False))
    progress()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(scan_scene,str(root),records[n]):n for n in names}
        for future in as_completed(jobs):
            try:
                result=future.result();results.append(result)
                print(result['scene'],result['complete_six_camera_captures'],result['unique_rigid_proposals'],flush=True)
            except Exception as error:
                errors.append(dict(scene=jobs[future],error=repr(error)));print(jobs[future],repr(error),flush=True)
            progress()
    write(out/'exit.json',dict(finished=time.time(),completed=len(results),errors=errors,
        metadata_scan_complete=len(results)==len(names),visual_screening_complete=False))


if __name__=='__main__':main()
