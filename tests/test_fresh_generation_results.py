import copy
import pytest
from tools.source_screening_state import sha
from tools.fresh_generation_results import terminal_results,previews_allowed,PARTIAL_READY,final_failed_rows


def result(tmp_path):
    p=tmp_path/'asset.ply';p.write_bytes(b'generated')
    return dict(status='incomplete',counts=dict(queries=2,generated=1),assets=[
        dict(obj_id='good',status='generated',raw_path=str(p),raw_sha256=sha(p)),
        dict(obj_id='bad',item_index=1,source=dict(instance_token='b'*32),status='failed',
            stages=dict(flux=dict(status='failed',error='CUDA out of memory')))])


def test_one_failed_object_does_not_discard_generated_objects(tmp_path):
    state=result(tmp_path);before=copy.deepcopy(state)
    summary=terminal_results(state,{'good','bad'})
    assert summary['generated_obj_ids']==['good'] and summary['failed']==1
    assert summary['held'][0]['state']=='failed_no_automatic_retry'
    assert state==before
    assert previews_allowed(PARTIAL_READY,True)
    assert not previews_allowed(PARTIAL_READY,False)


@pytest.mark.parametrize('change',[
    lambda s:s.update(status='running'),
    lambda s:s['assets'][1].update(status='pending'),
    lambda s:s['assets'][1].update(stages={}),
    lambda s:s['assets'][0].update(raw_sha256='changed'),
    lambda s:s['counts'].update(generated=2),
    lambda s:s['assets'][1].update(obj_id='good'),
])
def test_incomplete_or_corrupt_evidence_cannot_pass_as_terminal(tmp_path,change):
    state=result(tmp_path);change(state)
    with pytest.raises(ValueError):terminal_results(state,{'good','bad'})


def test_legacy_inflight_memory_failure_cannot_exclude_an_unresolved_member(tmp_path):
    from tools.build_automatic_capture_admission import classify_member
    state=result(tmp_path);state.pop('status');state.pop('counts')
    assert final_failed_rows(state)==[]
    context=dict(issues=set(),native_supported={'b'*32},admitted={'b'*32},mask_held=set(),
        geometry_held=set(),binding_failed=set(),generation_failed={r['source']['instance_token'] for r in final_failed_rows(state)},bound=set())
    assert classify_member('b'*32,'b'*32,[{}],context)==('pending','generation_geometry_or_binding_not_complete')


def test_finished_legacy_failure_and_explicit_single_attempt_failure_are_final(tmp_path):
    state=result(tmp_path)
    assert [r['obj_id'] for r in final_failed_rows(state)]==['bad']
    state.pop('status');state.pop('counts')
    state.update(maximum_attempts_per_stage=1,failed_stage_resume_allowed=False)
    assert [r['obj_id'] for r in final_failed_rows(state)]==['bad']
    state['failed_stage_resume_allowed']=True
    assert final_failed_rows(state)==[]


def test_stale_terminal_counts_do_not_hide_a_pending_stage(tmp_path):
    state=result(tmp_path);state['assets'][0]['status']='succeeded'
    assert final_failed_rows(state)==[]
