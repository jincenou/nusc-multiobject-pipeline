"""Inventory the exact 222+30 scope and scan raw opportunities without assets.

This is proposal generation, not source/mask or insertion approval. Human rows
remain pending the historical human intake. Outputs are compressed and atomic.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from tools.build_raw_multiobject_demo import RUN, ROOT, load_scene, candidates, read, write
from tools.source_track_policy import POLICY_PATH as TRACK_POLICY, TEMPORAL_POLICY_PATH

M = RUN/'consolidated_preparation_20261128/multiobject_rebuild_v1'
VIEW_FIELDS = ['instance_token','category','human','camera','source','sample_data_token',
               'timestamp_us','sample_token','annotation_token','bbox_xyxy','bbox_unclipped_xyxy',
               'projected_area_pixels','in_frame_fraction','visibility_token','distance_m','score',
               'size_wlh_m','translation_world_m','rotation_world_wxyz',
               'calibrated_sensor_token','ego_pose_token']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest():
    base_path = RUN/'inventory_reuse_v2/inventory_222.json'
    extension_path = RUN/'extensions/complex_environment30_20261125/selection/selected_scenes.json'
    base = [r['scene'] for r in read(base_path)['scenes']]
    extension = [r['scene'] for r in read(extension_path)]
    assert len(base) == len(set(base)) == 222
    assert len(extension) == len(set(extension)) == 30
    assert not set(base) & set(extension)
    contract = read(RUN/'consolidated_preparation_20261128/execution_contract.json')
    excluded = set(contract['excluded_scenes'])
    records = []
    for name in base+extension:
        parent = RUN if name in base else RUN/'extensions/complex_environment30_20261125'
        prepared = parent/'scenes'/name/'prepared.json'
        quality_path = prepared.parent/'quality/summary.json'
        quality = read(quality_path) if quality_path.is_file() else {}
        checkpoints = sorted((parent/'models'/name/'splatad/reconstruction/nerfstudio_models').glob('step-*.ckpt'))
        checkpoint = Path(quality['checkpoint']) if quality.get('checkpoint') else checkpoints[-1] if checkpoints else None
        present = bool(checkpoint and checkpoint.is_file())
        views = quality.get('views', [])
        usable_evidence = present and quality.get('finite_weights') is True and len(views) >= 6
        record = dict(scene=name,pool='original_222' if name in base else 'complex_environment_30',
              excluded=name in excluded, prepared=str(prepared),prepared_present=prepared.is_file(),
              checkpoint=str(checkpoint) if checkpoint else None,checkpoint_present=present,
              background_diagnostic_present=usable_evidence,background_visual_approval=False,
              quality_summary=str(quality_path) if quality_path.is_file() else None,
              recorded_render_views=len(views),
              minimum_diagnostic_psnr_db=min((v['psnr_db'] for v in views),default=None),
              status='excluded_by_existing_policy' if name in excluded else 'pending_raw_scan')
        records.append(record)
    return dict(original_scope=222,extension_scope=30,total_scope=252,
                evidence=[dict(path=str(p),sha256=digest(p)) for p in [base_path,extension_path]],
                excluded_scene_names=sorted(excluded),records=records)


def signature(record):
    prepared = Path(record['prepared'])
    meta = Path(read(prepared)['data'])/'v1.0-trainval'
    sources = [Path(__file__), ROOT/'tools/build_raw_multiobject_demo.py',
               ROOT/'tools/raw_source_candidate_policy.py',ROOT/'policies/raw_source_candidate_policy.json',
               ROOT/'policies/raw_source_demo_feedback.json',ROOT/'policies/object_time_exclusions.json']
    sources += [TRACK_POLICY, TEMPORAL_POLICY_PATH, ROOT/'tools/source_track_policy.py']
    sources += [meta/(n+'.json') for n in ['sample','sample_data','sample_annotation','calibrated_sensor','ego_pose','instance','category','scene','sensor','log']]
    return hashlib.sha256(json.dumps([(str(p),digest(p)) for p in sources]).encode()).hexdigest()


def scan(record, output):
    output = Path(output)
    if shutil.disk_usage(output).free < 5*1024**3:
        raise RuntimeError('5 GiB disk reserve reached')
    sig = signature(record)
    target = output/'scenes'/record['scene']/'raw_opportunities.json.gz'
    state = target.parent/'scan.json'
    if state.is_file() and target.is_file() and read(state).get('signature') == sig:
        return read(state)
    scene = load_scene(record['scene'])
    rows = candidates(scene)
    unique_rigid, unique_humans = set(), set()
    for row in rows:
        for member in row['members']:
            human = member['category'].startswith('human.')
            (unique_humans if human else unique_rigid).add(member['instance_token'])
            member['source_status'] = 'pending_human_window_and_actual_input_review' if human else 'pending_raw_visual_review'
            member['selected_view'] = {k:v for k,v in member['selected_view'].items() if k in VIEW_FIELDS}
            member['source_views'] = [{k:v for k,v in view.items() if k in VIEW_FIELDS} for view in member['source_views']]
        rigid = [m for m in row['members'] if not m['category'].startswith('human.')]
        row['rigid_proposals'] = len(rigid)
        row['pending_human_proposals'] = len(row['members'])-len(rigid)
        row['ranking_score'] = sum(min(m['selected_view']['score']/35000,2) *
            (1 if m['selected_view']['in_frame_fraction'] >= .98 else .4) for m in rigid)
        row['qualified_objects'] = None
        row['generation_ready'] = False
        row['insertion_ready'] = False
    rows.sort(key=lambda r:(r['ranking_score'],r['rigid_proposals']),reverse=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.writing')
    with gzip.open(temporary,'wt',encoding='utf-8') as f:
        json.dump(dict(scene=record['scene'],prepared=record['prepared'],metadata=str(scene['meta']),
                      asset_library_used_for_selection=False,centers=rows),f,ensure_ascii=False,separators=(',',':'))
    temporary.replace(target)
    result = dict(scene=record['scene'],signature=sig,status='raw_proposals_pending_review',
                  scanned_keyframes=len(scene['groups']),multiobject_proposal_times=len(rows),
                  rigid_multiobject_proposal_times=sum(r['rigid_proposals']>=2 for r in rows),
                  unique_rigid_proposals=len(unique_rigid),unique_human_proposals=len(unique_humans),
                  qualified_objects=None,generation_ready=False,asset_library_used_for_selection=False,
                  file=str(target),bytes=target.stat().st_size,finished=time.time(),
                  top_centers=[{k:r[k] for k in ['sample_token','timestamp_us','rigid_proposals','pending_human_proposals','ranking_score']} for r in rows[:3]])
    write(state,result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=M/'scope_scan_v1')
    parser.add_argument('--workers',type=int,default=8)
    args = parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    scope = manifest();write(out/'scope_manifest.json',scope)
    jobs = [r for r in scope['records'] if not r['excluded'] and r['prepared_present']]
    jobs.sort(key=lambda r:(not r['background_diagnostic_present'],r['scene']))
    results,errors=[],[]
    def progress():
        write(out/'progress.json',dict(pid=os.getpid(),updated=time.time(),total_scope=252,
              excluded=sum(r['excluded'] for r in scope['records']),jobs=len(jobs),
              missing_prepared=[r['scene'] for r in scope['records'] if not r['excluded'] and not r['prepared_present']],
              completed=len(results),errors=errors,proposal_review_complete=False,
              free_gib=shutil.disk_usage(out).free/1024**3,results=sorted(results,key=lambda r:r['scene'])))
    progress()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(scan,record,out):record['scene'] for record in jobs}
        for future in as_completed(futures):
            name=futures[future]
            try:
                result=future.result();results.append(result)
                print(name,result['multiobject_proposal_times'],result['unique_rigid_proposals'],result['unique_human_proposals'],flush=True)
            except Exception as error:
                errors.append(dict(scene=name,error=repr(error)));print(name,repr(error),flush=True)
            progress()
    write(out/'exit.json',dict(finished=time.time(),completed=len(results),errors=errors,
                              scope_accounted_for=len(results)+len(errors)+sum(r['excluded'] or not r['prepared_present'] for r in scope['records']),
                              raw_scan_complete=len(results)==len(jobs),source_selection_complete=False))


if __name__ == '__main__':
    main()
