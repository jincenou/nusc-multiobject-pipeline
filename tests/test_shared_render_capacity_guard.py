import fcntl
import pytest
from tools.shared_render_capacity_guard import CapacityGuard


def test_only_low_memory_idle_primary_leases_are_reserved(tmp_path):
    guard = CapacityGuard(tmp_path, 16384)
    active = (tmp_path/'3.lock').open('a')
    fcntl.flock(active, fcntl.LOCK_EX|fcntl.LOCK_NB)
    memory = {g:48000 for g in range(8)}
    memory.update({0:3000, 3:3400, 4:9800})
    try:
        result = guard.step(memory)
        assert result == {'protected_idle_cards':[0,4], 'active_primary_leases_untouched':[3]}
        for gpu in [1,2,5,6,7]:
            with (tmp_path/f'{gpu}.lock').open('a') as free:
                fcntl.flock(free, fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (tmp_path/'3.lock').open('a') as occupied:
            with pytest.raises(BlockingIOError):
                fcntl.flock(occupied, fcntl.LOCK_EX|fcntl.LOCK_NB)
        memory[4] = 16384
        assert guard.step(memory)['protected_idle_cards'] == [0]
        with (tmp_path/'4.lock').open('a') as restored:
            fcntl.flock(restored, fcntl.LOCK_EX|fcntl.LOCK_NB)
    finally:
        guard.close()
        active.close()
    for gpu in [0,3,4]:
        with (tmp_path/f'{gpu}.lock').open('a') as released:
            fcntl.flock(released, fcntl.LOCK_EX|fcntl.LOCK_NB)


def test_incomplete_observation_cannot_take_leases(tmp_path):
    guard = CapacityGuard(tmp_path, 16384)
    with pytest.raises(AssertionError):
        guard.step({0:1000})
    assert not guard.held
