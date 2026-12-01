"""Identity and frozen-template checks shared by degraded checkpoint tools."""
import hashlib
import json
import os
from pathlib import Path

from capture_groups import CAMERAS


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def require_owned_output(path):
    path = Path(path).resolve()
    project = Path(__file__).resolve().parents[1]
    roots = [project / 'experiments/degraded_splatad_20261201',
             project.parent / 'dataset/degraded']
    if not any(path.is_relative_to(root.resolve()) and path != root.resolve() for root in roots):
        raise ValueError('Output must be a subdirectory of this degraded task work/output root')
    return path


def validate_checkpoint_binding(spec, meta, checkpoint, expected_step, actual_step):
    checkpoint = Path(checkpoint).resolve()
    if type(expected_step) is not int or not 0 < expected_step < 30000:
        raise ValueError('Require a real intermediate checkpoint step in (0, 30000)')
    if actual_step != expected_step or meta.get('step') != expected_step:
        raise ValueError('Actual checkpoint/cache step differs from explicitly requested step')
    bound = spec['checkpoint']
    if bound['step'] != expected_step:
        raise ValueError('Manifest checkpoint step differs')
    if Path(bound['path']).resolve() != checkpoint or Path(meta['checkpoint']).resolve() != checkpoint:
        raise ValueError('Manifest/cache does not select the explicit checkpoint')
    config = checkpoint.parent.parent / 'config.yml'
    if Path(bound['config_path']).resolve() != config or Path(meta['config']).resolve() != config:
        raise ValueError('Config does not belong to the selected checkpoint run')
    for field, path, cache_field in [('sha256', checkpoint, 'checkpoint_sha256'),
                                     ('config_sha256', config, 'config_sha256')]:
        digest = sha(path)
        if bound[field] != digest or meta.get(cache_field) != digest:
            raise ValueError('Checkpoint/config content differs from manifest or capture cache')
    if meta.get('degraded_cache_schema') != 1:
        raise ValueError('Require a newly recovered, checkpoint-bound degraded capture cache')
    return config


def frozen_temporal_rows(spec, scene):
    """Preserve original windows and list order without discovering new segments."""
    if spec.get('degraded_contract_version') != 1 or not spec.get('stage_id') or not spec.get('source_version'):
        raise ValueError('Require an identified frozen degraded manifest')
    if spec.get('independent_capture_contracts') is not True or spec.get('motion_export'):
        raise ValueError('Require frozen rigid members and existing motion payloads')
    result = []
    seen = set()
    for bundle in spec['bundles']:
        gid = bundle['source_group_id']
        if not gid or gid in seen:
            raise ValueError('Duplicate or empty source group ID')
        seen.add(gid)
        plans = [json.loads(Path(member['plan']).read_text()) for member in bundle['members']]
        tokens = [plan['instance_token'] for plan in plans]
        if len(tokens) < 2 or len(tokens) != len(set(tokens)) or any(m['kind'] != 'rigid' for m in bundle['members']):
            raise ValueError('Require the original complete rigid multi-object combination')
        if bundle.get('requested_subsets', [tokens]) != [tokens]:
            raise ValueError('Degraded replay cannot select another member subset')
        views = bundle['source_views']
        signature = sorted((v['camera'], v['sample_data_token'], v['timestamp_us']) for v in views)
        if len(views) != 6 or {v['camera'] for v in views} != set(CAMERAS):
            raise ValueError('Source template must have six distinct cameras')
        for plan in plans:
            if sorted((v['camera'], v['sample_data_token'], v['timestamp_us']) for v in plan['rows']) != signature:
                raise ValueError('Plan exposure differs from frozen template')
        frozen = bundle.get('frozen_window')
        original = bundle.get('source_group_temporal') or {}
        window = frozen['window_id'] if frozen else original.get('segment_id', gid)
        frame = frozen['frame_index'] if frozen else original.get('frame_index', 0)
        if bundle.get('source_window_id') not in (None, window):
            raise ValueError('Manifest source window differs from frozen temporal metadata')
        if bundle.get('source_window_order') not in (None, frame):
            raise ValueError('Manifest frame index differs from frozen temporal metadata')
        result.append(dict(capture_id=gid, timestamp_us=min(v[2] for v in signature),
            segment_id=canonical(dict(scene=scene, stage_id=spec['stage_id'], source_subset=bundle['source_subset'],
                                      source_window_id=window, checkpoint=spec['checkpoint']['sha256'])),
            frame_index=frame, subsets=[tokens], source_window_id=window,
            source_group_temporal=original, frozen_window=frozen))
    return result


def source_view(bundle, camera, exposure, timestamp):
    matches = [v for v in bundle['source_views'] if
               (v['camera'], v['sample_data_token'], v['timestamp_us']) == (camera, exposure, timestamp)]
    if len(matches) != 1:
        raise ValueError('Missing/ambiguous source exposure')
    return matches[0]


def link_source_gt(view, destination):
    """Reuse exact published GT bytes; never write through a shared inode."""
    source = Path(view['source_files']['gt']['path'])
    expected = view['source_files']['gt']['sha256']
    if sha(source) != expected:
        raise ValueError('Frozen source GT hash changed')
    destination = Path(destination)
    if destination.exists():
        if sha(destination) != expected:
            raise ValueError('Existing output GT differs from frozen source')
        return
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != 18:  # EXDEV: different filesystems, preserve exact bytes.
            raise
        import shutil
        with destination.open('xb') as out, source.open('rb') as original:
            shutil.copyfileobj(original, out)
