from pathlib import Path
import pytest
from tools.source_screening_state import write
from tools.resume_waiting_shared_gpu_queues import verify_waiting_states


def setup_queue(tmp_path,state,worker_state):
    output=tmp_path/'capture'
    write(tmp_path/'queue.json',dict(jobs=[dict(output=str(output),spec='spec.json')]))
    if state:write(output/'pipeline_status.json',dict(state=state))
    write(tmp_path/'pipeline/gpu0.json',dict(state=worker_state,worker_slot=0,spec='spec.json'))
    return output


@pytest.mark.parametrize('state',['saving','saving_shared_batch','preparing','rendering_shared_batch'])
def test_no_children_does_not_authorize_interrupting_parent_work(tmp_path,state):
    setup_queue(tmp_path,state,'running')
    with pytest.raises(AssertionError):verify_waiting_states(tmp_path,[])


def test_idle_shared_capacity_wait_is_eligible(tmp_path):
    setup_queue(tmp_path,None,'waiting_shared_capacity')
    assert verify_waiting_states(tmp_path,[])['active_waiting_jobs']==[]


def test_pre_render_wait_must_match_parent_job(tmp_path):
    output=setup_queue(tmp_path,'rendering','running')
    assert verify_waiting_states(tmp_path,[output])['active_waiting_jobs']==[str(output)]
    write(tmp_path/'pipeline/gpu1.json',dict(state='running',worker_slot=1))
    with pytest.raises(AssertionError,match='Another shared worker'):verify_waiting_states(tmp_path,[output])
