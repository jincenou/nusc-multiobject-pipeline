import hashlib
import json
from pathlib import Path

import pytest

from tools.finalize_existing_ready_queue import build, visibility_resolution, sha


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def record(tmp_path):
    plan = tmp_path/'plan.json'
    rows = [dict(camera=c, sample_data_token=c, timestamp_us=100+i)
            for i, c in enumerate(['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT',
                                   'CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT'])]
    write(plan, dict(asset_id='asset', instance_token='instance', rows=rows))
    digest = sha(plan)
    recipe = dict(scene='scene', exposures=[[r['camera'],r['sample_data_token'],r['timestamp_us']] for r in rows],
                  members={'instance':dict(plan_sha256=digest)})
    folder = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    probe = tmp_path/folder/'signal.json'
    write(probe, dict(members={'instance':dict(eligible=False, human_exempt=False, reason='insufficient_signal')},
                      omitted_instances=['instance'], eligible_instances=[]))
    return dict(state='omitted_by_visibility_at_selected_capture', scene='scene', asset_id='asset',
        instance_token='instance', plan=str(plan), plan_sha256=digest,
        capture_probe=dict(probe=str(probe), probe_sha256=sha(probe), recipe=recipe))


def test_visibility_skip_resolves_probe_without_visual_approval(tmp_path):
    r = record(tmp_path)
    result = visibility_resolution(r, {r['plan_sha256']})
    assert result['visual_approval'] is False
    assert result['disposition'] == 'resolve_selected_probe_only_keep_other_supported_times'


def test_changed_version_and_unproven_skip_remain_pending(tmp_path):
    r = record(tmp_path)
    assert visibility_resolution(r, {'different-plan'}) is None
    r['state'] = 'omitted_by_visibility'
    assert visibility_resolution(r, {r['plan_sha256']}) is None


def test_wrong_capture_and_changed_probe_cannot_resolve_review(tmp_path):
    r = record(tmp_path)
    r['capture_probe']['recipe']['exposures'][0][2] += 1
    with pytest.raises(ValueError, match='render recipe'):
        visibility_resolution(r, {r['plan_sha256']})
    r = record(tmp_path)
    write(Path(r['capture_probe']['probe']), {})
    with pytest.raises(ValueError, match='signal'):
        visibility_resolution(r, {r['plan_sha256']})


def test_visibility_skip_unblocks_scene_but_never_overrides_known_heading_hold(tmp_path):
    r = record(tmp_path)
    pilot = tmp_path/'pilot'
    write(pilot/'scenes/scene/selection.json', dict(requested_new_assets=[r]))
    index = tmp_path/'index.json'; write(index, dict(records=[r]))
    rollup = tmp_path/'review.json'; write(rollup, dict(sources=[], assets=[]))
    packages = tmp_path/'packages'
    manifest = packages/'scene.json'
    write(manifest, dict(bundles=[dict(members=[dict(plan=r['plan'])])]))
    write(packages/'queue.json', dict(scenes=[dict(scene='scene', manifest=str(manifest), manifest_sha256=sha(manifest))]))
    result = build(packages, rollup, [pilot], [index])
    assert len(result['scenes']) == 1 and result['awaiting_representatives'] == []
    assert len(result['visibility_filtered_representatives']) == 1
    write(rollup, dict(sources=[], assets=[dict(scene='scene', asset_id='asset', instance_token='instance', decision='hold_heading_reversed')]))
    held = build(packages, rollup, [pilot], [index], output_name='held.json')
    assert held['scenes'] == [] and len(held['awaiting_representatives']) == 1
