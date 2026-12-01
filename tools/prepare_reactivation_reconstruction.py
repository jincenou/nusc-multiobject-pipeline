"""Freeze fresh reconstruction jobs for explicitly reactivated scenes.

Register official multi-observation target identities independently of the asset
library. Do not restore deleted assets or certify visual insertion quality.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import time

from prepare_reconstruction import prepare, write


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--raw', type=Path, default=Path('/mnt/public_data/nuScenes'))
    parser.add_argument('--scenes', nargs='+', required=True)
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    args = parser.parse_args()
    base, out, raw = args.base.resolve(), args.output.resolve(), args.raw.resolve()
    if out.exists():
        raise ValueError('Require a fresh reconstruction run')
    if len(args.scenes) != len(set(args.scenes)) or len(args.gpus) != len(set(args.gpus)):
        raise ValueError('Duplicate scenes or GPUs')
    out.mkdir(parents=True)
    data = raw/'v1.0-trainval'
    read = lambda name: json.loads((data/(name+'.json')).read_text())
    scenes = {x['token']:x['name'] for x in read('scene') if x['name'] in args.scenes}
    assert set(scenes.values()) == set(args.scenes)
    samples = {x['token']:x for x in read('sample') if x['scene_token'] in scenes}
    categories = {x['token']:x['name'] for x in read('category')}
    instances = {x['token']:categories[x['category_token']] for x in read('instance')}
    annotations = defaultdict(list)
    for row in read('sample_annotation'):
        if row['sample_token'] in samples:
            annotations[row['instance_token']].append(row)
    assets = []
    selected_categories = {'vehicle.car','vehicle.truck','vehicle.bus.rigid',
        'vehicle.bus.bendy','vehicle.trailer','vehicle.construction',
        'movable_object.barrier','movable_object.trafficcone'}
    for token, rows in sorted(annotations.items()):
        category = instances[token]
        if category not in selected_categories and not category.startswith('human.pedestrian.'):
            continue
        scene_names = {scenes[samples[r['sample_token']]['scene_token']] for r in rows}
        assert len(scene_names) == 1
        times = [samples[r['sample_token']]['timestamp'] for r in rows]
        assets.append(dict(scene=next(iter(scene_names)), instance_token=token,
            asset_id='official_reconstruction_registration:'+token, category=category,
            identity_verified=True, quality_approved=False, payload_status='not_requested',
            annotation_count=len(rows), first_timestamp_us=min(times), last_timestamp_us=max(times),
            provenance='Official nuScenes annotation identity; not an approved/generated asset'))
    inventory = out/'inventory/official_instance_registry.json'
    write(inventory, dict(status='training_identity_registry_only', assets=assets,
        raw_table_hashes={name:sha(data/(name+'.json')) for name in ['scene','sample','instance','category','sample_annotation']}))
    prepared = prepare(raw, inventory, args.scenes, out/'scenes')
    for record in prepared:
        rows = json.loads((Path(record['data'])/'v1.0-trainval/sample_data.json').read_text())
        cameras = [r for r in rows if '/CAM_' in r['filename']]
        assert cameras and all((r['height'], r['width']) == (900,1600) for r in cameras)
    shutil.copytree(base/'source', out/'source', ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    code = out/'code'; code.mkdir()
    for name in ['reconstruction_queue.py','audit_reconstruction.py','probe_native.py']:
        shutil.copy2(base/'code'/name, code/name)
    shutil.copy2(base/'code/train_reconstruction.py',code/'base_train_reconstruction.py')
    shutil.copy2(Path(__file__).with_name('train_reactivation_reconstruction.py'),code/'train_reconstruction.py')
    for name in ['native.py','capture_groups.py','image_geometry.py']:
        shutil.copy2(base/name,out/name)
    # Use the working compiled backend; all training outputs remain run-owned.
    (out/'torch_extensions').symlink_to(base/'torch_extensions',target_is_directory=True)
    original = json.loads((base/'queue_manifest.json').read_text())
    manifest = {k:original[k] for k in ['python','iterations','minimum_free_gpu_mib',
        'minimum_available_ram_gib','disable_thp','hasim','image_geometry']}
    manifest.update(created=time.time(), gpus=args.gpus, setup_slots=2,
        disk_reserve_gib=5, checkpoint_budget_gib=6,
        training_entrypoint='train_reconstruction.py',
        audit_script=str(code/'audit_reconstruction.py'), external_queue_states=[],
        retained_checkpoint_steps=[4000], final_checkpoint_step=30000,
        scope='Explicitly reactivated scenes for degraded-reconstruction plus same-instance asset insertion pairs',
        training_authorization='User explicitly requested retraining scene-0012 and scene-1004 and continuing this task.',
        new_asset_generation=False, automatic_pair_publication=False,
        jobs=[dict(scene=r['scene'],prepared=str(out/'scenes'/r['scene']/'prepared.json'),
                   editable_instances=len(r['editable_instance_tokens'])) for r in prepared])
    files = [p for name in ['source','code','scenes','inventory'] for p in (out/name).rglob('*')
             if p.is_file() and p.suffix in ('.json','.py') and not p.is_symlink()]
    files += [out/name for name in ['native.py','capture_groups.py','image_geometry.py']]
    manifest['file_sha256']={str(p):sha(p) for p in sorted(files)}
    write(out/'queue_manifest.json',manifest)
    summary=dict(created=time.time(),scenes=args.scenes,gpus=args.gpus,
        editable_instances={r['scene']:len(r['editable_instance_tokens']) for r in prepared},
        categories=dict(Counter(a['category'] for a in assets)),
        geometry=[900,1600],disk_reserve_gib=5,old_checkpoints_overwritten=False,
        retained_steps=[4000],final_step=30000,quality_approved=False,
        queue_manifest_sha256=sha(out/'queue_manifest.json'))
    write(out/'preparation_receipt.json',summary)
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
