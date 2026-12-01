import pytest
from tools.handoff_unattempted_capacity_captures import untouched_suffix


def test_only_exact_unattempted_suffix_can_continue():
    assert untouched_suffix(['a','b','c','d'],{'a','b'},'before_capture:c')==['c','d']


@pytest.mark.parametrize('ordered,completed,phase',[
    (['a','b','c'],{'a','c'},'before_capture:b'),
    (['a','b'],{'a'},'before_capture:a'),
    (['a','b'],{'a'},'before_model_load'),
    (['a','a','b'],{'a'},'before_capture:b'),
    (['a','b'],set(),'before_capture:a'),
    (['a','b'],{'a','b'},'before_capture:c'),
])
def test_attempted_or_ambiguous_boundaries_are_rejected(ordered,completed,phase):
    with pytest.raises(ValueError):untouched_suffix(ordered,completed,phase)
