import pytest
from delta_subsets import select_subsets

def test_delta_preserves_temporal_planned_order():
 p=[('a',),('b',),('a','b')]
 assert select_subsets({'requested_subsets':[['b','a'],['b']]},p)==[('b',),('a','b')]
 assert select_subsets({'requested_subsets':[]},p)==[]
 assert select_subsets({},p)==p

@pytest.mark.parametrize('requested',[[['c']],[[]],[['a'],['a']]])
def test_invalid_delta_rejected(requested):
 with pytest.raises(ValueError):select_subsets({'requested_subsets':requested},[('a',)])
