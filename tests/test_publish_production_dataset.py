import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('production_publisher', Path(__file__).parents[1] / 'tools/publish_production_dataset.py')
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def fixture(tmp_path):
    run = tmp_path / 'run'; q = run / 'review'; f = q / 'visual'; out = tmp_path / 'dataset'
    group = run / 'groups/group1'; group.mkdir(parents=True)
    plan = run / 'plan.json'; m.write(plan, {'instance_token': 'instance'})
    audit = dict(scene='scene-test', split='train', instance_tokens=['instance'], views=[], training_quality_certified=False,
                 recipe=dict(scene='scene-test', members={'instance': dict(plan_sha256=m.digest(plan), motion_sha256='motion')}, exposures=[]))
    evidence = dict(status='hold_off_object_removal', views=[])
    for i, camera in enumerate(m.CAMERAS):
        v = dict(camera=camera, sample_data_token=str(i), timestamp_us=1000000 + i,
                 instance_tokens=['instance'], restoration_max_error=0, files={})
        v['object_visibility'] = [dict(instance_token='instance', camera=camera,
            sample_data_token=str(i), timestamp_us=1000000+i, asset_id='asset',
            unoccluded_in_frame_pixels=2200, visible_fraction=2000/2200,
            alpha_threshold=0.01, visible_pixels=2000, alpha_mass=1800.0)]
        for role in m.ROLES:
            image = group / f'{camera}_{role}.png'; image.write_bytes((camera + role).encode())
            v['files'][role] = dict(path=image.name, sha256=m.digest(image))
        audit['views'].append(v)
        audit['recipe']['exposures'].append([camera, str(i), 1000000 + i])
        evidence['views'].append(dict(camera=camera, sample_data_token=str(i), timestamp_us=1000000 + i))
    ap = group / 'audit.json'; m.write(ap, audit)
    evidence.update(audit=str(ap), audit_sha256=m.digest(ap))
    manifest = run / 'manifest.json'; m.write(manifest, dict(bundles=[dict(members=[dict(plan=str(plan), kind='rigid')])]))
    rp = q / 'scene.json'; m.write(rp, dict(manifest_sha256=m.digest(manifest), results=[evidence]))
    snapshot = dict(root=str(run.resolve()), tasks=[dict(scene='scene-test', manifest=str(manifest), audits=[[str(ap), m.digest(ap)]])], excluded=[], incomplete=[])
    m.write(q / 'snapshot.json', snapshot)
    m.write(q / 'status.json', dict(state='completed', results=[dict(scene='scene-test', state='checked', output=str(rp), output_sha256=m.digest(rp))]))
    pp = run / 'control/final_input_quality_policy.json'; m.write(pp, dict(version='final_input_v1'))
    m.write(run / 'control/config.json', dict(excluded_scenes=[]))
    m.write(f / 'selection.json', dict(rows=[dict(scene='scene-test', audit=str(ap), audit_sha256=m.digest(ap))]))
    sheet = f / 'scene-test.jpg'; sheet.write_bytes(b'review sheet')
    review = dict(policy_sha256=m.digest(pp), snapshot_sha256=m.digest(q / 'snapshot.json'),
                  selection_sha256=m.digest(f / 'selection.json'), scene_exclusions={}, instance_exclusions=[],
                  scenes=[dict(scene='scene-test', sheet=sheet.name, sheet_sha256=m.digest(sheet), sample_audits=[m.digest(ap)])])
    m.write(f / 'decisions.json', review)
    out.mkdir(); (out / 'current').symlink_to('versions/old')
    return run, q, f / 'decisions.json', out, audit, evidence


def test_removal_warning_allowed_and_hardlinks_preserve_six_cameras(tmp_path):
    run, q, review, out, audit, _ = fixture(tmp_path)
    result = m.publish(run, q, review, out, {'train': ['scene-test'], 'val': []})
    assert result['groups'] == 1 and result['unique_exposure_pairs'] == 6
    assert not result['exhaustive_visual_review']
    published = out / 'current'
    group = json.loads((published / 'metadata/groups.jsonl').read_text())
    assert {v['camera'] for v in group['views']} == set(m.CAMERAS)
    for v in group['views']:
        source = run / 'groups/group1' / f"{v['camera']}_input.png"
        assert source.stat().st_ino == (published / v['files']['input']['path']).stat().st_ino
    assert result['previous_current'] == 'versions/old'


@pytest.mark.parametrize('fault', ['missing_camera', 'repeated_exposure', 'wrong_split', 'restoration_error', 'invalid_evidence'])
def test_contract_failures_remain_hard_failures(tmp_path, fault):
    *_, audit, evidence = fixture(tmp_path)
    if fault == 'missing_camera': audit['views'].pop()
    if fault == 'repeated_exposure': audit['views'][0]['sample_data_token'] = audit['views'][1]['sample_data_token']
    if fault == 'wrong_split': audit['split'] = 'val'
    if fault == 'restoration_error': audit['views'][0]['restoration_max_error'] = 1
    if fault == 'invalid_evidence': evidence['status'] = 'invalid_evidence'
    with pytest.raises(ValueError):
        m.validate_group(audit, evidence, {'train': ['scene-test'], 'val': []})


def test_changed_image_does_not_switch_current(tmp_path):
    run, q, review, out, *_ = fixture(tmp_path)
    (run / 'groups/group1/CAM_FRONT_input.png').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='Hash mismatch'):
        m.publish(run, q, review, out, {'train': ['scene-test'], 'val': []})
    assert (out / 'current').readlink() == Path('versions/old')


def test_unfinished_audit_does_not_publish(tmp_path):
    run, q, review, out, *_ = fixture(tmp_path)
    status = m.read(q / 'status.json'); status['state'] = 'running'; m.write(q / 'status.json', status)
    with pytest.raises(ValueError, match='still running'):
        m.publish(run, q, review, out, {'train': ['scene-test'], 'val': []})
    assert (out / 'current').readlink() == Path('versions/old')


def test_conflicting_repeated_exposure_fails():
    unique = {}; m.add_unique(unique, 'key', {'files': 'a'})
    m.add_unique(unique, 'key', {'files': 'a'})
    with pytest.raises(ValueError, match='Conflicting'):
        m.add_unique(unique, 'key', {'files': 'b'})


def test_auxiliary_masks_are_exported_and_hash_checked(tmp_path):
    source = tmp_path/'source'; source.mkdir()
    mask = source/'CAM_FRONT_instance_0_alpha.png'; mask.write_bytes(b'mask')
    audit = dict(views=[dict(camera='CAM_FRONT', files={
        'instance_0_alpha': dict(path=mask.name, sha256=m.digest(mask))})])
    exported = m.link_auxiliary_masks(audit, source, tmp_path/'output', 'group1', m.FileVerifier())
    target = tmp_path/'output'/exported['CAM_FRONT']['instance_0_alpha']['path']
    assert target.read_bytes() == b'mask'
    assert target.stat().st_ino == mask.stat().st_ino
    mask.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Hash mismatch'):
        m.link_auxiliary_masks(audit, source, tmp_path/'output2', 'group1', m.FileVerifier())


def test_image_verification_is_reused_across_incremental_publications(tmp_path,monkeypatch):
    image=tmp_path/'image.png';image.write_bytes(b'immutable image bytes')
    expected=m.digest(image);calls=[];original=m.digest
    def tracked(path):calls.append(str(path));return original(path)
    monkeypatch.setattr(m,'digest',tracked)
    first=m.FileVerifier();first.check(image,expected)
    linked=tmp_path/'published.png';linked.hardlink_to(image)
    second=m.FileVerifier();second.check(linked,expected)
    assert calls==[str(image)] and second.image_cache_hits==1
    with pytest.raises(ValueError,match='Hash mismatch'):second.check(linked,'wrong expected hash')
    # Same-size edits change mtime and require a fresh content hash.
    st=image.stat();image.write_bytes(b'changed image bytes!!')
    import os
    os.utime(image,ns=(st.st_atime_ns,st.st_mtime_ns+1_000_000))
    with pytest.raises(ValueError,match='Hash mismatch'):m.FileVerifier().check(image,expected)
    assert len(calls)==2


def test_final_input_evidence_still_requires_complete_group(tmp_path):
    *_, audit, evidence = fixture(tmp_path)
    evidence['status'] = 'final_input_evidence_pass_pending_visual_review'
    m.validate_group(audit, evidence, {'train': ['scene-test'], 'val': []})
    audit['views'].pop()
    with pytest.raises(ValueError, match='Incomplete six-camera'):
        m.validate_group(audit, evidence, {'train': ['scene-test'], 'val': []})


def test_retired_group_does_not_require_deleted_images_or_switch_current(tmp_path):
    run, q, review, out, *_ = fixture(tmp_path)
    group = run/'groups/group1'
    m.write(group/'retired_output.json', dict(schema=1,
        reason='redundant_combination_same_capture',
        audit_sha256=m.digest(group/'audit.json'),
        retained_audit_sha256='a'*64, published_dataset='/published'))
    for image in group.glob('*.png'):
        image.unlink()
    with pytest.raises(ValueError, match='No accepted'):
        m.publish(run, q, review, out, {'train': ['scene-test'], 'val': []})
    assert (out/'current').readlink() == Path('versions/old')


def test_excluded_instance_is_not_published(tmp_path):
    run, q, review, out, *_ = fixture(tmp_path)
    decision = m.read(review); decision['instance_exclusions'] = [dict(scene='scene-test', instance_token='instance', reason='visible geometry error')]
    m.write(review, decision)
    with pytest.raises(ValueError, match='No accepted'):
        m.publish(run, q, review, out, {'train': ['scene-test'], 'val': []})
    assert (out / 'current').readlink() == Path('versions/old')


def test_global_scene_exclusion_does_not_read_deleted_scene_files(tmp_path, monkeypatch):
    import shutil
    run, q, review, out, *_ = fixture(tmp_path)
    monkeypatch.setattr(m, 'global_scene_exclusions', lambda: {'scene-test': 'user deletion'})
    shutil.rmtree(run/'groups')
    (run/'manifest.json').unlink()
    (q/'scene.json').unlink()
    (review.parent/'scene-test.jpg').unlink()
    with pytest.raises(ValueError, match='No accepted'):
        m.publish(run, q, review, out, {'train': ['scene-test'], 'val': []})
    assert (out/'current').readlink() == Path('versions/old')


def test_group_exclusion_requires_exact_snapshot_hash(tmp_path):
    run, q, review, out, *_ = fixture(tmp_path)
    decision=m.read(review)
    decision['group_exclusions']=[dict(scene='scene-test',audit_sha256='stale',reason='rear identity mismatch')]
    m.write(review,decision)
    with pytest.raises(ValueError,match='not bound'):
        m.publish(run,q,review,out,{'train':['scene-test'],'val':[]})
    decision['group_exclusions'][0]['audit_sha256']=m.digest(run/'groups/group1/audit.json')
    m.write(review,decision)
    with pytest.raises(ValueError,match='No accepted'):
        m.publish(run,q,review,out,{'train':['scene-test'],'val':[]})
    assert (out/'current').readlink()==Path('versions/old')
