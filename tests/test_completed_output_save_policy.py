import pytest
from tools.publish_production_dataset import save_without_new_visual_review


def test_explicit_save_mode_does_not_require_another_visual_sample():
    assert save_without_new_visual_review(
        {'completed_output_mode':'save_without_per_clip_visual_review'},
        {'visual_review_required':False},
        {'decision':'save_completed_without_new_visual_review'})


@pytest.mark.parametrize('config,policy', [({},{}),
    ({'completed_output_mode':'save_without_per_clip_visual_review'},{'visual_review_required':True}),
    ({},{'visual_review_required':False})])
def test_legacy_visual_policy_cannot_be_silently_bypassed(config,policy):
    with pytest.raises(ValueError,match='explicit completed-output policy'):
        save_without_new_visual_review(config,policy,{'decision':'save_completed_without_new_visual_review'})


def test_existing_review_receipts_remain_reusable():
    assert not save_without_new_visual_review({}, {}, {'decision':'accept','sheet':'old-sample.jpg'})
