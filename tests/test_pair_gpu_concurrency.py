from tools.continue_prepared_scenes import gpu_can_accept

def test_second_scene_allowed_with_headroom():
    assert gpu_can_accept(1,40000,7000,2,30000)

def test_never_third_or_without_headroom():
    assert not gpu_can_accept(2,40000,7000,2,30000)
    assert not gpu_can_accept(1,20000,27000,2,30000)

def test_foreign_busy_card_not_claimed():
    assert not gpu_can_accept(0,40000,7000,2,30000)
    assert gpu_can_accept(0,47000,100,2,30000)

def test_previous_limit_preserved():
    assert not gpu_can_accept(1,40000,7000,1,30000)
