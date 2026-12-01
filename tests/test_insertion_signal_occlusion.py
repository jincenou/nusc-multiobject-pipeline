from tools.insertion_signal_policy_v2 import assess


def observation(token, camera, pixels, fraction, mass=None):
    return dict(instance_token=token, camera=camera, visible_pixels=pixels,
                alpha_mass=pixels if mass is None else mass, alpha_threshold=.01,
                visible_fraction=fraction)


def test_severe_occlusion_removed_per_object_not_whole_group():
    rows=[observation('car','front',3000,.1), observation('truck','front',8000,.7)]
    result=assess([dict(object_visibility=rows)],dict(car='rigid',truck='rigid'))
    assert result['eligible_instances']==['truck']
    assert result['disposition']=='replan_subset'


def test_one_clear_camera_keeps_the_object_and_partial_adjacent_view():
    rows=[observation('car','front',1131,.5),observation('car','left',3000,.03)]
    result=assess([dict(object_visibility=rows)],dict(car='rigid'))
    assert result['disposition']=='keep'
    assert result['members']['car']['qualifying_cameras']==['front']
    assert len(rows)==2


def test_human_is_exempt_and_far_vehicle_is_not():
    rows=[observation('human','front',96,.02),observation('car','front',96,1)]
    result=assess([dict(object_visibility=rows)],dict(human='human',car='rigid'))
    assert result['eligible_instances']==['human']


def test_different_cameras_cannot_supply_separate_halves_of_requirement():
    rows=[observation('car','front',900,.9),observation('car','left',5000,.1)]
    assert assess([dict(object_visibility=rows)],dict(car='rigid'))['disposition']=='skip'
