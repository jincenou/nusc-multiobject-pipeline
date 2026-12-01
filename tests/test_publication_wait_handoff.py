import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from tools.source_screening_state import write
from tools.handoff_waiting_publication_queue import append_wait_evidence,waiting_snapshot,all_threads_stopped,render_finishing


def kernel_line(path,pid,waiting=True):
    s=path.stat()
    return f'1: {"-> " if waiting else ""}FLOCK ADVISORY WRITE {pid} {os.major(s.st_dev):x}:{os.minor(s.st_dev):x}:{s.st_ino} 0 EOF'


def prepare_case(tmp_path,state='saving'):
    output=tmp_path/'capture';dataset=tmp_path/'dataset';dataset.mkdir()
    lock=dataset/'.append.lock';lock.touch()
    write(tmp_path/'queue.json',dict(dataset=str(dataset),jobs=[dict(output=str(output),spec='spec.json')]))
    write(tmp_path/'pipeline/status.json',dict(state='running'))
    write(tmp_path/'pipeline/gpu2.json',dict(state='running'))
    write(output/'pipeline_status.json',dict(state=state))
    return lock,output


def test_exact_kernel_lock_wait_is_required(tmp_path):
    lock,output=prepare_case(tmp_path);other=tmp_path/'other';other.touch()
    assert append_wait_evidence(lock,123,kernel_line(lock,123))['device_inode'][-1]==lock.stat().st_ino
    for lines in ['',kernel_line(lock,124),kernel_line(other,123),kernel_line(lock,123,False),
                  kernel_line(lock,123)+'\n'+kernel_line(lock,123,False)]:
        with pytest.raises(ValueError,match='exact append lock'):append_wait_evidence(lock,123,lines)


@pytest.mark.parametrize('state',['preparing','rendering','preparing_shared_render','rendering_shared_batch','saving_shared_batch'])
def test_active_work_cannot_be_adopted(tmp_path,state):
    lock,output=prepare_case(tmp_path,state)
    with pytest.raises(ValueError,match='active prepare/render/batch'):
        waiting_snapshot(tmp_path,123,kernel_line(lock,123))


def test_multiworker_and_already_committed_save_rejected(tmp_path):
    lock,output=prepare_case(tmp_path)
    write(tmp_path/'pipeline/gpu1.json',dict(state='running'))
    with pytest.raises(ValueError,match='one active queue worker'):waiting_snapshot(tmp_path,123,'')
    (tmp_path/'pipeline/gpu1.json').unlink()
    write(output/'save_receipt.json',dict(state='saved'))
    with pytest.raises(ValueError,match='already committed'):waiting_snapshot(tmp_path,123,'')


def test_gate_reservation_waits_until_gpu_work_finishes_before_save(tmp_path):
    lock,output=prepare_case(tmp_path,'rendering')
    assert render_finishing(tmp_path) is None
    write(output/'pilot/status.json',dict(state='running',counters=dict(failed=0)))
    assert render_finishing(tmp_path) is None
    write(output/'pilot/status.json',dict(state='finished_candidates',counters=dict(failed=0)))
    assert render_finishing(tmp_path)['output']==str(output)
    write(output/'pipeline_status.json',dict(state='saving'))
    assert render_finishing(tmp_path) is None


def test_real_kernel_wait_rechecked_after_stop_and_lock_grant(tmp_path):
    lock,output=prepare_case(tmp_path)
    with lock.open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX)
        child=subprocess.Popen([sys.executable,'-c',
            'import fcntl,sys,time; f=open(sys.argv[1],"a"); fcntl.flock(f,fcntl.LOCK_EX); time.sleep(20)',str(lock)])
        try:
            deadline=time.monotonic()+5
            while True:
                try:before=waiting_snapshot(tmp_path,child.pid);break
                except ValueError:
                    if time.monotonic()>deadline:raise
                    time.sleep(.01)
            assert before['active']['status']['state']=='saving'
            os.kill(child.pid,signal.SIGSTOP)
            deadline=time.monotonic()+5
            while not all_threads_stopped(child.pid):
                assert time.monotonic()<deadline
                time.sleep(.01)
            after=waiting_snapshot(tmp_path,child.pid,gate_owner_pid=os.getpid(),require_wait=False)
            assert after['append_gate']['pid']==os.getpid()
            # Stopping can remove the child's kernel wait entry. An owned gate
            # is mandatory: releasing it invalidates the handoff proof.
            fcntl.flock(owner,fcntl.LOCK_UN)
            with pytest.raises(ValueError,match='does not own'):
                waiting_snapshot(tmp_path,child.pid,gate_owner_pid=os.getpid(),require_wait=False)
        finally:
            child.terminate();os.kill(child.pid,signal.SIGCONT);child.wait(timeout=5)
