import pytest
from tools.freeze_rigid_source_decisions import memberships


def fixture_index():
    return dict(names={'a': 'R01', 'b': 'R02'}, frames=[
        dict(members=[dict(instance_token='a'), dict(instance_token='b')]),
        dict(members=[dict(instance_token='a')])])


def test_undecided_source_cannot_disappear():
    with pytest.raises(ValueError, match='Every proposed instance'):
        memberships(fixture_index(), dict(accept={'R01': [0, 1]}, reject={}))


def test_real_departure_keeps_identity_and_complete_membership():
    assert memberships(fixture_index(), dict(accept={'R01': [0, 1], 'R02': [0, 1]}, reject={})) == [['a', 'b'], ['a']]


def test_selected_frames_must_exist():
    with pytest.raises(ValueError, match='frame indices'):
        memberships(fixture_index(), dict(accept={'R01': [0, 5]}, reject={'R02': 'Source obscured'}))
