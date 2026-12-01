"""An explicit reviewed scene asset set, independent of image-quality thresholds."""
import json
from pathlib import Path


def readiness_reasons(config, job):
    if not config.get('require_scene_asset_readiness', False):
        return []
    path = config.get('scene_asset_readiness')
    if not path:
        return ['scene_asset_readiness_registry_missing']
    try:
        record = json.loads(Path(path).read_text()).get('scenes', {}).get(job['scene'], {})
        if record.get('state') != 'ready_for_pairs':
            return ['scene_asset_selection_not_closed']
        if not record.get('version'):
            return ['scene_asset_set_version_missing']
        actual = sorted(a['asset_id'] for a in job['assets'])
        expected = record.get('asset_ids', [])
        if not actual or len(set(expected)) != len(expected) or sorted(expected) != actual:
            return ['scene_asset_set_changed_requires_review']
        if record.get('checkpoint_path') != job['checkpoint']['path']:
            return ['scene_checkpoint_changed_requires_review']
        evidence = record.get('selection_review')
        if not evidence or not Path(evidence).is_file():
            return ['scene_asset_selection_review_missing']
    except (OSError, ValueError, TypeError, KeyError):
        return ['scene_asset_readiness_registry_unreadable']
    return []
