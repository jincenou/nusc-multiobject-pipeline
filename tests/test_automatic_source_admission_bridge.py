import copy
import json
import pytest
from tools.segment_asset_supplement import validate_source_admission,sha,automatic_source_evidence
from tools.check_source_masks_batch import check


def row(tmp_path):
    source=tmp_path/'source.jpg';source.write_bytes(b'fixed native pixels')
    view=dict(sample_data_token='exposure',annotation_token='annotation',source=str(source),source_sha256=sha(source),bbox_xyxy=[1,2,3,4],timestamp_us=123)
    proof=tmp_path/'admission.json';proof.write_text(json.dumps(dict(objects=[dict(physical_instance_token='identity',state='automatic_source_candidate_pending_mask',chosen=dict(scene='scene-test',instance_token='identity',view=view))])))
    return dict(source_review_status='automatic_GT_source_candidate_pending_mask',source_admission_mode='automatic_GT_visibility_geometry_and_native_pixels',physical_instance_token='identity',instance_token='identity',scene='scene-test',selected_view=view,source_views=[copy.deepcopy(view)],source_review_evidence=[dict(path=str(proof),sha256=sha(proof))])


def test_accepts_exact_hashed_machine_source_without_claiming_visual_review(tmp_path):
    validate_source_admission(row(tmp_path))


@pytest.mark.parametrize('field,value',[('sample_data_token','other'),('bbox_xyxy',[0,0,99,99]),('source_sha256','wrong')])
def test_changed_source_cannot_bypass_frozen_decision(tmp_path,field,value):
    r=row(tmp_path);r['selected_view'][field]=value
    with pytest.raises(ValueError,match='source view changed'):validate_source_admission(r)


def test_failed_preparation_is_not_a_quality_rejection_for_every_object(tmp_path):
    (tmp_path/'preparation.json').write_text(json.dumps(dict(status='needs_failed_task_repair',completed_views=0,expected_views=513)))
    with pytest.raises(ValueError,match='did not complete'):check(tmp_path,tmp_path/'qa')
