"""Turn bounded machine checks into explicitly automatic package decisions."""
import argparse
from pathlib import Path
import sys
import random
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha
from tools.freeze_reviewed_supplement import batch_deferrals


def reasons_for(row, deferred=False):
    reasons=[];vehicle=row['category'] in {'car','truck','bus','van','suv','sedan','pickup'}
    if deferred:reasons.append('existing_explicit_issue_no_retry')
    if row['category'] not in {'car','truck','bus','van','suv','sedan','pickup','barrier','cone','trash_can'}:
        reasons.append('unsupported_automatic_orientation_category')
    if not row['geometry_integrity_passed']:reasons.append('geometry_integrity_failed')
    if row['maximum_source_similarity']<.5:reasons.append('weak_source_render_consistency')
    if row['aspect_distortion_to_gt']>(1.25 if vehicle else 1.5):reasons.append('excessive_proportion_distortion_to_GT')
    if vehicle and row['heading']['margin']<.03:reasons.append('ambiguous_pose_constrained_heading')
    return reasons


def main(batch,scores_path,output=None,receipt_path=None):
    scores=read(scores_path);generation=read(batch/'generation/generation.json')
    assert scores['identity']['generation_sha256']==sha(batch/'generation/generation.json')
    assert Path(scores['identity']['batch'])==batch.resolve()
    rows={r['item_index']:r for r in scores['objects']};errors={r['item_index']:r for r in scores['held']}
    deferred=batch_deferrals(batch);decisions=[]
    for asset in generation['assets']:
        row=rows.get(asset['item_index'])
        if row:
            assert row['raw_sha256']==asset['raw_sha256'] and row['instance_token']==asset['source']['instance_token']
            reasons=reasons_for(row,asset['source']['instance_token'] in deferred)
        else:reasons=['missing_machine_evidence:'+str(errors.get(asset['item_index']))]
        decision=dict(item_index=asset['item_index'],obj_id=asset['obj_id'],
            decision='proceed_to_insertion' if not reasons else 'defer_geometry_issue_no_retry',
            evidence=str(scores_path.resolve()),evidence_sha256=sha(scores_path),
            review_method='Automatic integrity + GT proportion + pose-constrained DINOv2 comparison; no individual visual inspection',
            visually_reviewed=False,reasons=reasons,
            note='Machine checks only; semantic details may escape these checks. Small random sample is recorded separately; failures are held without regeneration.')
        if row:
            decision['machine_metrics']=dict(heading_margin=row['heading']['margin'],maximum_source_similarity=row['maximum_source_similarity'],aspect_distortion=row['aspect_distortion_to_gt'])
            obstacle={'barrier':'long_axis_to_box_long_axis','cone':'upright_cone','trash_can':'long_axis_to_box_long_axis'}.get(row['category'])
            if obstacle:decision['orientation_mode']=obstacle
            else:
                decision.update(front=row['heading']['front'],heading_confidence=min(.99,.7+row['heading']['margin']),
                    heading_confidence_is_calibrated_probability=False)
        decisions.append(decision)
    output=output or batch/'geometry_reviews.json'
    if output.exists() and read(output)!=decisions:raise ValueError('Existing geometry decisions are immutable')
    write(output,decisions)
    passing=[d for d in decisions if d['decision']=='proceed_to_insertion'];seed=int(sha(scores_path)[:16],16)
    sample=random.Random(seed).sample(passing,min(5,len(passing)))
    receipt=dict(method='batch_automatic_geometry_v1',accepted=len(passing),deferred=len(decisions)-len(passing),
        thresholds=dict(minimum_source_similarity=.5,maximum_vehicle_proportion_distortion=1.25,
            maximum_obstacle_proportion_distortion=1.5,minimum_vehicle_heading_margin=.03),
        evidence=dict(path=str(scores_path.resolve()),sha256=sha(scores_path)),
        small_calibration_scope='Current six-asset cohort; no population-level quality certification',
        random_sample=dict(seed=seed,item_indices=[d['item_index'] for d in sample],status='not_yet_viewed'),
        per_asset_visual_inspection_required=False,automatically_approve_known_holds=False)
    write(receipt_path or batch/'geometry_automatic_receipt.json',receipt)
    print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--scores',type=Path,required=True)
    p.add_argument('--output-reviews',type=Path);p.add_argument('--receipt',type=Path)
    a=p.parse_args();main(a.batch.resolve(),a.scores.resolve(),a.output_reviews,a.receipt)
