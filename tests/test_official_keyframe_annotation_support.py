"""Camera/sample asynchrony must not admit unrelated or unsupported instances."""
from tools.audit_prepared_physical_contract import is_annotated_keyframe


def test_exact_annotated_keyframe_supports_asynchronous_camera():
    row = dict(is_key_frame=True, sample_token='sample-a', timestamp=100)
    assert is_annotated_keyframe(row, 'car-a', {'car-a': {'sample-a'}})


def test_non_keyframe_does_not_receive_boundary_exception():
    row = dict(is_key_frame=False, sample_token='sample-a', timestamp=100)
    assert not is_annotated_keyframe(row, 'car-a', {'car-a': {'sample-a'}})


def test_annotation_must_match_both_sample_and_instance():
    row = dict(is_key_frame=True, sample_token='sample-a')
    assert not is_annotated_keyframe(row, 'car-a', {'car-a': {'sample-b'}})
    assert not is_annotated_keyframe(row, 'car-a', {'car-b': {'sample-a'}})


def test_missing_or_non_boolean_keyframe_flag_is_rejected():
    for flag in [None, 1, 'true']:
        assert not is_annotated_keyframe(dict(is_key_frame=flag, sample_token='sample-a'),
                                        'car-a', {'car-a': {'sample-a'}})
