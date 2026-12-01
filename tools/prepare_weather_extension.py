"""Prepare a disjoint, frozen continuation queue; never change a live queue."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from prepare_reconstruction import prepare, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    base, root = a.base.resolve(), a.root.resolve()
    selected = json.loads((root/'selection/selected_scenes.json').read_text())
    full_registry = root/'selection/full_scene_asset_candidates.json'
    candidates = json.loads((full_registry if full_registry.exists() else root/'selection/asset_candidates.json').read_text())
    names = [s['scene'] for s in selected]
    old = {j['scene'] for n in ['queue', 'followup']
           for j in json.loads((base/(n+'_manifest.json')).read_text())['jobs']}
    assert len(names) == len(set(names)) == 30 and not set(names) & old
    if (root/'queue_manifest.json').exists():
        raise ValueError('A frozen extension already exists; inspect rather than overwrite')
    inventory = root/'inventory/candidate_registry.json'
    write(inventory, dict(
        status='source_identity_registry_not_published_assets',
        notes=['Identity verified against official annotations only; candidate quality and generated payloads are not approved.',
               'Explicit registration preserves stationary vehicles and obstacles for future same-instance insertion.'],
        assets=[dict(asset_id=r['review_id'], scene=r['scene'], instance_token=r['instance_token'],
                     category=r['category'], identity_verified=True, quality_approved=False,
                     payload_status='candidate_only', source=r['selected_view']) for r in candidates]))
    for folder in ['source', 'code']:
        if not (root/folder).exists():
            shutil.copytree(base/folder, root/folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        else:
            for path in (base/folder).rglob('*'):
                if path.is_file() and path.suffix in ('.py', '.json'):
                    assert path.read_bytes() == (root/folder/path.relative_to(base/folder)).read_bytes()
    for name in ['native.py', 'capture_groups.py', 'image_geometry.py']:
        shutil.copy2(base/name, root/name)
    completed=[]; pending=[]
    inventory_sha=hashlib.sha256(inventory.read_bytes()).hexdigest()
    for name in names:
        directory=root/'scenes'/name
        if (directory/'prepared.json').exists():
            record=json.loads((directory/'prepared.json').read_text())
            assert record['source_inventory_sha256'] == inventory_sha and record['all_sensor_files_present']
            completed.append({k:v for k,v in record.items() if k!='assets'})
        else:
            if directory.exists():
                receipt=root/'preparation_incomplete'/str(time.time_ns())
                receipt.mkdir(parents=True)
                directory.rename(receipt/name)
            pending.append(name)
    jobs = completed + (prepare(Path('/mnt/public_data/nuScenes'), inventory, pending, root/'scenes') if pending else [])
    jobs.sort(key=lambda j:names.index(j['scene']))
    write(root/'scenes/prepared_scenes.json',jobs)
    for job in jobs:
        rows=json.loads((Path(job['data'])/'v1.0-trainval/sample_data.json').read_text())
        camera_rows=[r for r in rows if '/CAM_' in r['filename']]
        assert camera_rows and all((r['height'],r['width']) == (900,1600) for r in camera_rows)
    previous = json.loads((base/'followup_manifest.json').read_text())
    manifest = {k:previous[k] for k in ['python','iterations','minimum_free_gpu_mib',
        'minimum_available_ram_gib','disk_reserve_gib','checkpoint_budget_gib','setup_slots',
        'disable_thp','training_entrypoint','hasim','image_geometry']}
    manifest.update(gpus=[2,3,4,5,6,7], created=time.time(),
        audit_script=str(root/'code/audit_reconstruction.py'),
        scope='30 additional source-screened night/rain scenes; no overlap with the original 222 scenes',
        training_authorization='User 2026-11-25 explicitly requests 30 complex-environment scenes and preliminary asset demos on GPUs 2-7.',
        external_queue_states=[str(base/(n+'_status.json')) for n in ['queue','followup']],
        jobs=[dict(scene=j['scene'], prepared=str(root/'scenes'/j['scene']/'prepared.json'),
                   editable_instances=len(j['editable_instance_tokens'])) for j in jobs])
    paths=[p for folder in ['source','code','scenes','inventory'] for p in (root/folder).rglob('*')
           if p.is_file() and p.suffix in ('.json','.py') and not p.is_symlink()]
    paths += [root/n for n in ['native.py','capture_groups.py','image_geometry.py']]
    # Preserve the base run's recorded external code dependencies as well.
    paths += [Path(p) for p in previous['file_sha256'] if not Path(p).is_relative_to(base)]
    manifest['file_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
    write(root/'queue_manifest.json', manifest)
    write(root/'preparation_receipt.json',dict(created=time.time(),original_scenes=len(old),
        additional_scenes=len(names),combined_scenes=len(old)+len(names),
        registered_candidate_objects=sum(j['editable_instances'] for j in manifest['jobs']),
        dimensions=[900,1600],gpus=manifest['gpus'],source_snapshot_reused_from=str(base/'source'),
        status='prepared_for_continuation_after_original_queue',quality_approved=False))
    print(json.dumps(json.loads((root/'preparation_receipt.json').read_text())),flush=True)


if __name__ == '__main__':
    main()
