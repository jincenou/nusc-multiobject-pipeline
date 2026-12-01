from tools.report_fresh_scope_coverage import source_partition,object_stage


def test_source_partition_exposes_missing_routes_and_conflicting_holds():
    p=source_partition({'a','b','c'},{'a','b'},{'c'}, {'b'}, {'a'})
    assert p['ready_for_generation']==1 and p['held_source_or_mask']==2
    assert not any(v for k,v in p.items() if k not in ['ready_for_generation','held_source_or_mask'])
    p=source_partition({'a','b'},{'a','b'},{'a'},set(),{'a'})
    assert p['conflicting_ready_and_held']==['a'] and p['missing_frozen_generation_route']==['b']


def context():
    return dict(source_held=set(),mask_held=set(),issues=set(),routes={'a'},generation_failed=set(),
        geometry_held=set(),binding_failed=set(),bound=set(),packages=set(),native_counts={},
        generated=set(),registry=set())


def test_native_unavailability_is_not_a_source_quality_failure_or_unattempted_asset_completion():
    c=context();assert object_stage('a',c)=='generation_not_started'
    c['packages']={'a'};assert object_stage('a',c)=='packaged_native_support_unavailable'
    c['native_counts']['a']=2;assert object_stage('a',c)=='waiting_native_binding'


def test_reserved_or_generated_asset_is_not_called_bound():
    c=context();c['registry']={'a'};assert object_stage('a',c)=='generation_reserved_or_running'
    c['generated']={'a'};assert object_stage('a',c)=='waiting_geometry_or_packaging'
    c['bound']={'a'};assert object_stage('a',c)=='bound_available_for_capture_selection'
    c['issues']={'a'};assert object_stage('a',c)=='held_explicit_sample_issue'
