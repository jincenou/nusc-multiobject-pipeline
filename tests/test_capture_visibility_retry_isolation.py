from temporal_subsets import plan_temporal_subsets
import copy
import pytest
from tools.render_object_subsets_v9 import capture_subsets,visibility_resolution


def test_occlusion_retry_does_not_create_extra_combinations_at_next_time():
    rows=plan_temporal_subsets([
        dict(capture_id='first',timestamp_us=100,supported_instances=['a','b']),
        dict(capture_id='second',timestamp_us=200,supported_instances=['a','b'])],
        scene='scene',seed=1,additional_budget=0,max_gap_us=600000,combination_policy='all_eligible_once')
    current=capture_subsets({},rows[0]['subsets'])
    current.append(('a',))  # b is too small at the first capture.
    assert current==[('a','b'),('a',)]
    assert capture_subsets({},rows[1]['subsets'])==[('a','b')]
    assert rows[0]['subsets']==[('a','b')]


def test_requested_delta_combinations_remain_independent():
    planned=[('a','b')]
    current=capture_subsets(dict(requested_subsets=[['b','a']]),planned)
    current.append(('a',))
    assert planned==[('a','b')]


@pytest.mark.parametrize('spec',[
    dict(temporal_contract=dict(temporal_contract_version=2)),
    dict(independent_capture_contracts=True),
])
@pytest.mark.parametrize('disposition,eligible',[('replan_subset',['a','b']),('skip',[])])
def test_frozen_capture_is_held_instead_of_shrunk_or_retried(spec,disposition,eligible):
    signal=dict(disposition=disposition,requires_rerender=bool(eligible),eligible_instances=eligible,
        omitted_instances=['c'],members=dict(a={'eligible':True},b={'eligible':True},c={'eligible':False}))
    before=copy.deepcopy(signal);result=visibility_resolution(spec,signal)
    assert result['disposition']=='hold_complete_capture' and not result['requires_rerender']
    assert not result['automatic_subset_retry'] and result['frozen_membership_preserved']
    assert result['members']==signal['members'] and signal==before


def test_successful_frozen_members_and_legacy_policy_are_unchanged():
    passing=dict(disposition='keep',eligible_instances=['a','b'],requires_rerender=False)
    assert visibility_resolution(dict(independent_capture_contracts=True),passing)==passing
    legacy=dict(disposition='replan_subset',eligible_instances=['a'],requires_rerender=True)
    assert visibility_resolution({},legacy)==legacy
