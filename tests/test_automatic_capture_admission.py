from tools.build_automatic_capture_admission import classify_member,eligible_views


def context():
    return dict(issues=set(),native_supported={'object'},admitted={'object'},mask_held=set(),geometry_held=set(),
                binding_failed=set(),generation_failed=set(),bound={'object'})


def test_unadmitted_source_or_unfinished_generation_cannot_be_frozen_usable():
    c=context();c['admitted']=set()
    assert classify_member('object','object',[{}],c)==('pending','source_input_not_admitted')
    c=context();c['bound']=set()
    assert classify_member('object','object',[{}],c)==('pending','generation_geometry_or_binding_not_complete')


def test_sample_hold_wins_over_ready_package():
    c=context();c['issues']={'object'}
    assert classify_member('object','object',[{}],c)==('excluded','explicit_issue_hold')


def test_native_missing_is_an_explicit_execution_exclusion():
    c=context();c['native_supported']=set()
    assert classify_member('object','object',[{}],c)==('excluded','native_actor_unavailable_at_capture')


def test_source_hold_is_explicit_and_different_from_pending_input():
    c=context();c['admitted']=set();c['source_held']={'object':{'reason':'failed source checks'}}
    assert classify_member('object','object',[{}],c)==('excluded','source_input_quality_unusable')


def test_target_rejection_does_not_revoke_original_asset_admission():
    c=context()
    assert classify_member('object','object',[],c)==('excluded','target_view_quality_unusable')
    assert classify_member('object','object',[{}],c)==('usable','bound_native_capture_supported')


def test_all_real_views_are_considered_for_target_visibility():
    v=dict(visibility_token=2,in_frame_fraction=1,bbox_xyxy=[0,0,200,200],sample_token='sample',sample_data_token='exposure',score=100)
    member=dict(instance_token='unknown',category='vehicle.car',selected_view=v,source_views=[v,dict(v,visibility_token=4)])
    assert len(eligible_views('scene-test',member))==1


def test_shared_asset_failures_follow_physical_identity():
    c=context();c['admitted']={'physical'};c['geometry_held']={'physical'}
    assert classify_member('object','physical',[{}],c)==('excluded','geometry_unusable')
    c['geometry_held']=set();c['generation_failed']={'physical'}
    assert classify_member('object','physical',[{}],c)==('excluded','generation_failed')


def test_alias_still_requires_its_own_official_binding():
    c=context();c['admitted']={'physical'};c['bound']={'different_scene_alias'}
    c['binding_failed']={'different_scene_alias'}
    assert classify_member('object','physical',[{}],c)==('pending','generation_geometry_or_binding_not_complete')
    c['bound'].add('object')
    assert classify_member('object','physical',[{}],c)==('usable','bound_native_capture_supported')
