import fcntl
import pytest
from tools.source_screening_state import write,sha
from tools.follow_capture_admission import terminal_inputs,next_directory,production_state,continuation_state,active_limit,launch_joint
from tools.build_automatic_capture_admission import build


def seed(fresh):
    fresh.mkdir(exist_ok=True)
    for name in ['deferred_objects.json','execution_policy_v2.json','generation_cohort.json']:
        write(fresh/name,{})


def test_progress_changes_do_not_rescan_but_terminal_binding_does(tmp_path):
    seed(tmp_path)
    binding=tmp_path/'generation_batches/batch0001/bindings'
    before=terminal_inputs(tmp_path)['fingerprint']
    write(binding/'status.json',dict(state='running',completed=1))
    assert terminal_inputs(tmp_path)['fingerprint']==before
    write(binding/'status.json',dict(state='running',completed=2))
    assert terminal_inputs(tmp_path)['fingerprint']==before
    write(binding/'asset_handoff.json',dict(objects=[{'instance_token':'a'}]))
    write(binding/'status.json',dict(state='completed',bound=1))
    assert terminal_inputs(tmp_path)['fingerprint']!=before


def test_new_issue_hold_triggers_accounting_without_generation_change(tmp_path):
    seed(tmp_path);before=terminal_inputs(tmp_path)['fingerprint']
    write(tmp_path/'deferred_objects.json',{'objects':[{'instance_token':'a'}]})
    assert terminal_inputs(tmp_path)['fingerprint']!=before


def test_native_support_selection_change_triggers_new_full_scope_accounting(tmp_path):
    seed(tmp_path);before=terminal_inputs(tmp_path)['fingerprint']
    path=tmp_path/'native_support_current.json'
    write(path,dict(root='native04'))
    first=terminal_inputs(tmp_path)
    assert first['fingerprint']!=before
    assert any(r['path']==str(path) for r in first['evidence'])
    write(path,dict(root='native05'))
    assert terminal_inputs(tmp_path)['fingerprint']!=first['fingerprint']


def test_numbering_preserves_incomplete_attempts(tmp_path):
    (tmp_path/'joint05').mkdir();(tmp_path/'joint09').mkdir();(tmp_path/'joint_misc').mkdir()
    assert next_directory(tmp_path,'joint').name=='joint10'


def test_admission_writer_cannot_race_another_capture_reservation(tmp_path):
    seed(tmp_path)
    with (tmp_path/'.capture_admission.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            build(tmp_path,tmp_path/'native',tmp_path/'admission',tmp_path/'joint')
    assert not (tmp_path/'admission').exists() and not (tmp_path/'joint').exists()


def test_failed_output_is_terminal_and_never_treated_as_saved(tmp_path):
    jobs=[]
    for name in ['saved','failed','pending']:
        jobs.append(dict(output=str(tmp_path/name)))
    write(tmp_path/'joint01/queue.json',dict(jobs=jobs))
    write(tmp_path/'saved/save_receipt.json',dict(state='saved'))
    write(tmp_path/'failed/pipeline_status.json',dict(state='deferred'))
    assert production_state(tmp_path)==dict(jobs=3,running_controllers=0,saved=1,deferred=1,pending=1)


@pytest.mark.parametrize('state',['waiting_terminal_asset_decisions_or_production','upstream_terminal_incomplete_preserved',
    'completed_automatic_followup_pending_final_scope_audit'])
def test_resume_keeps_terminal_fingerprint_and_includes_manual_queues(tmp_path,state):
    admission=tmp_path/'automatic_capture_admission01';write(admission/'summary.json',dict(next_capacity_batch_needed=0))
    for n in ['joint01','joint02']:write(tmp_path/n/'queue.json',dict(jobs=[]))
    snapshot=tmp_path/'predecessor.json'
    write(snapshot,dict(state=state,owned_joint_queues=[str(tmp_path/'joint01/queue.json')],
        scans=[dict(admission=str(admission),summary_sha256=sha(admission/'summary.json'),joint=str(tmp_path/'joint01'),input_fingerprint='terminal-fingerprint')]))
    scans,owned,fingerprint,more,binding=continuation_state(tmp_path,snapshot)
    assert len(scans)==1 and len(owned)==2 and fingerprint=='terminal-fingerprint' and not more
    assert binding['sha256']==sha(snapshot)
    write(admission/'summary.json',dict(changed=True))
    with pytest.raises(ValueError,match='evidence changed'):continuation_state(tmp_path,snapshot)


def test_unfinished_admission_writer_cannot_be_resumed_as_committed(tmp_path):
    snapshot=tmp_path/'previous.json';write(snapshot,dict(state='building_full_scope_admission'))
    with pytest.raises(ValueError,match='unfinished'):continuation_state(tmp_path,snapshot)


def test_runtime_capacity_can_change_without_restarting_scheduler(tmp_path):
    assert active_limit(tmp_path,2)==2
    path=tmp_path/'parallel_resource_authorization_20261130.json'
    write(path,dict(automatic_capture_maximum_active_joint_queues=8))
    assert active_limit(tmp_path,2)==8
    write(path,dict(automatic_capture_maximum_active_joint_queues=9))
    with pytest.raises(ValueError):active_limit(tmp_path,2)


def test_existing_launch_is_reused_without_starting_any_process(tmp_path,monkeypatch):
    import tools.follow_capture_admission as follow
    queue=tmp_path/'queue.json';write(queue,dict(jobs=[]))
    previous=dict(pid=999999,queue_sha256=sha(queue));write(tmp_path/'launch.json',previous)
    monkeypatch.setattr(follow.subprocess,'Popen',lambda *a,**k:pytest.fail('Existing queue must never launch again'))
    assert launch_joint(queue,1)==previous
    write(queue,dict(jobs=['changed']))
    with pytest.raises(AssertionError,match='changed queue'):launch_joint(queue,1)


def test_scheduler_handoff_rejects_admission_or_other_children():
    from tools.handoff_capture_scheduler import assert_quiescent,ROOT
    waiting=dict(state='waiting_terminal_asset_decisions_or_production')
    assert_quiescent(waiting,[dict(command=['python',str(ROOT/'tools/run_rigid_dataset_pipeline.py'),'--queue','queued'])])
    with pytest.raises(ValueError,match='still writing'):
        assert_quiescent(dict(state='building_full_scope_admission'),[])
    with pytest.raises(ValueError,match='non-render child'):
        assert_quiescent(waiting,[dict(command=['python',str(ROOT/'tools/build_automatic_capture_admission.py')])])
