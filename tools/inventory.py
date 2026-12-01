"""Read-only eligibility inventory. A declared identity is not quality approval."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text())


def rigid_packages(library):
    """Discover packages independently of the potentially stale catalogue.

    Prefer each package's current metadata. Preserve catalogue-only entries so
    missing payloads remain visible as errors rather than silently disappearing.
    """
    root = library / 'rigid'
    # The consolidated catalogue uses library-relative release paths. Prefer
    # it over the legacy package-local index after an asset-library migration.
    catalogue_path = library / 'manifests/asset_library_rigid.json'
    catalogue_root = library
    if not catalogue_path.exists():
        catalogue_path = root / 'asset_library_rigid.json'
        catalogue_root = root
    catalogue = read(catalogue_path)['assets']
    packages = {}
    for asset in catalogue:
        path = catalogue_root / asset['source_path']
        packages[path.resolve()] = (asset, path)
    for manifest in sorted(root.glob('*/*/asset.json')):
        if manifest.relative_to(root).parts[0].startswith('_'):
            continue
        asset = read(manifest)
        path = manifest.parent / asset.get('source_path', 'asset.ply')
        packages[path.resolve()] = (asset, path)
    return catalogue, list(packages.values())


def inventory(library, raw, checkpoint_roots):
    tables = raw / 'v1.0-trainval'
    scenes = {x['token']: x['name'] for x in read(tables / 'scene.json')}
    samples = {x['token']: scenes[x['scene_token']] for x in read(tables / 'sample.json')}
    instances = {x['token']: x for x in read(tables / 'instance.json')}
    annotations = {x['token']: x for x in read(tables / 'sample_annotation.json')}
    results = []
    for path in sorted((library / 'human').glob('HN*/manifest.json')):
        m = read(path)
        selection = m.get('provenance', {}).get('selection', {})
        token = selection.get('instance_token')
        errors = []
        first = annotations.get(instances.get(token, {}).get('first_annotation_token'), {})
        scene = samples.get(first.get('sample_token'))
        if not first:
            errors.append('instance_missing_from_official_tables')
        if scene != m.get('scene_id'):
            errors.append('scene_mismatch')
        for frame in selection.get('keyframes', []):
            ann = annotations.get(frame.get('annotation_token'), {})
            if ann.get('instance_token') != token:
                errors.append('keyframe_annotation_identity_mismatch')
        for rel in ['asset_4dgs.npz', 'runtime', 'refs/frame_mapping.json', 'insertion.json']:
            if not (path.parent / rel).exists():
                errors.append('missing:' + rel)
        results.append(dict(kind='human', asset_id=m['obj_id'], manifest=str(path),
                            scene=scene, instance_token=token, identity_verified=not errors,
                            errors=sorted(set(errors)), quality_approved=m.get('quality_approved', False)))
    catalogue, packages = rigid_packages(library)
    rigid = [a for a, _ in packages]
    for a, asset_path in packages:
        if a['dataset'] != 'nuscenes':
            continue
        p = a.get('provenance', {})
        source = p.get('source', {})
        token = source.get('instance_token') or p.get('instance_token')
        binding = source.get('production_identity') or p.get('production_identity', {})
        native_parts = (binding.get('native_id') or '').split(':')
        if not token and binding.get('status') == 'matched' and len(native_parts) == 3:
            if native_parts[0] == 'nuscenes' and native_parts[1] == p.get('scene_id'):
                token = native_parts[2]
        first = annotations.get(instances.get(token, {}).get('first_annotation_token'), {})
        official_scene = samples.get(first.get('sample_token'))
        scene = p.get('scene_id')
        errors = []
        if not first:
            errors.append('official_identity_unresolved')
        elif official_scene != scene:
            errors.append('scene_mismatch')
        if not asset_path.is_file():
            errors.append('asset_missing')
        results.append(dict(kind='rigid', asset_id=a['uid'], asset_path=str(asset_path),
                            scene=scene, instance_token=token, identity_verified=not errors,
                            errors=errors, category=a['category'], source=source,
                            identity_basis=binding.get('protocol', 'direct instance field'),
                            source_projection_verified=False,
                            quality_status=a.get('status'), heading_verified=a.get('canonical', {}).get('heading_verified')))
    checkpoints = []
    for root in checkpoint_roots:
        for ckpt in sorted(root.glob('**/nerfstudio_models/step-*.ckpt')):
            config = ckpt.parent.parent / 'config.yml'
            if not config.exists():
                continue
            match = re.search(r'^\s+sequence: (scene-\d+)', config.read_text(), re.M)
            checkpoints.append(dict(path=str(ckpt), config=str(config), scene=match[1] if match else None,
                                    step=int(ckpt.stem.split('-')[-1]), bytes=ckpt.stat().st_size))
    covered = {x['scene'] for x in checkpoints if x['step'] >= 30000}
    summary = dict(rigid_catalogue_total=len(catalogue), rigid_discovered_total=len(rigid),
                   rigid_sources=dict(Counter(x['dataset'] for x in rigid)),
                   human_nuscenes_total=sum(x['kind'] == 'human' for x in results),
                   identity_verified_by_kind=dict(Counter(x['kind'] for x in results if x['identity_verified'])),
                   unique_linked_instances_by_kind={kind:len({x['instance_token'] for x in results if x['identity_verified'] and x['kind']==kind}) for kind in ['human','rigid']},
                   errors=dict(Counter(e for x in results for e in x['errors'])),
                   checkpoint_scenes_30k=sorted(covered),
                   covered_assets=[dict(asset_id=x['asset_id'], kind=x['kind'], scene=x['scene'], identity_verified=x['identity_verified']) for x in results if x['scene'] in covered],
                   scope='Current rigid packages plus catalogue-only entries and HN packages; production requires separate admission. Identity is not visual/geometry certification.')
    return dict(summary=summary, assets=results, checkpoints=checkpoints)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--checkpoint-root', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = inventory(a.library, a.raw, a.checkpoint_root)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    brief={k:v for k,v in result['summary'].items() if k not in ['covered_assets','checkpoint_scenes_30k']}
    brief['checkpoint_scene_count']=len(result['summary']['checkpoint_scenes_30k'])
    brief['covered_asset_counts']=dict(Counter(x['kind'] for x in result['summary']['covered_assets']))
    print(json.dumps(brief, ensure_ascii=False, indent=2))
