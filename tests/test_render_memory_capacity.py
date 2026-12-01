import pytest
from tools.source_screening_state import read
from tools.render_memory_capacity import frozen_memory_thresholds,wait_for_memory


def test_thresholds_only_apply_to_frozen_captures():
    assert frozen_memory_thresholds({})==(0,0)
    assert frozen_memory_thresholds(dict(temporal_contract=dict(temporal_contract_version=2)))==(6144,4096)
    assert frozen_memory_thresholds(dict(independent_capture_contracts=True))==(6144,4096)


def test_ready_memory_admits_without_wait_or_cache_clear(tmp_path):
    def unexpected():raise AssertionError('No waiting or cache clearing needed')
    wait_for_memory(tmp_path,'capture',4096,5,lambda:8192*2**20,unexpected,
                    sleep=lambda _:unexpected(),disk_free=lambda:100)
    assert not (tmp_path/'capacity_wait.json').exists()


def test_releasing_own_cache_can_restore_capacity_without_wait(tmp_path):
    memory=iter([100,5000]);clears=[]
    wait_for_memory(tmp_path,'capture',4096,5,lambda:next(memory)*2**20,lambda:clears.append(True),
                    sleep=lambda _:pytest.fail('Capacity already available'),disk_free=lambda:100)
    assert clears==[True] and not (tmp_path/'capacity_wait.json').exists()


def test_low_memory_waits_before_next_capture_and_records_no_retry(tmp_path):
    memory=iter([100,100,5000]);clears=[];waits=[]
    def sleep(seconds):
        state=read(tmp_path/'capacity_wait.json')
        assert state['state']=='waiting_gpu_memory_before_unattempted_render'
        assert not state['render_retry']
        waits.append(seconds)
    wait_for_memory(tmp_path,'before_capture:original-id',4096,5,lambda:next(memory)*2**20,
                    lambda:clears.append(True),sleep=sleep,disk_free=lambda:100)
    state=read(tmp_path/'capacity_wait.json')
    assert waits==[5] and clears==[True]
    assert state['state']=='capacity_restored_before_unattempted_render' and state['waits']==1
    assert state['phase']=='before_capture:original-id' and not state['render_retry']


def test_disk_reserve_still_applies_during_gpu_wait(tmp_path):
    disk=iter([100,4])
    with pytest.raises(RuntimeError,match='Disk reserve reached'):
        wait_for_memory(tmp_path,'capture',4096,5,lambda:100*2**20,lambda:None,
                        sleep=lambda _:None,disk_free=lambda:next(disk))
