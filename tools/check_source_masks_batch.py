"""Check a completed source-mask batch numerically and prepare fresh inputs.

The source images already have explicit GT admission. These checks concern
mask integrity/locality only. They are not claimed to be visual judgments.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import label

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import valid_segment, sha, read, write


def mask_metrics(mask, bbox):
    mask=np.asarray(mask,dtype=bool)
    if mask.ndim!=2 or not mask.any():raise ValueError('Empty or non-planar mask')
    x0,y0,x1,y1=bbox
    if not all(math.isfinite(x) for x in bbox) or x1<=x0 or y1<=y0:raise ValueError('Invalid GT box')
    yy,xx=np.where(mask);count=len(xx)
    inside=(xx>=math.floor(x0))&(xx<math.ceil(x1))&(yy>=math.floor(y0))&(yy<math.ceil(y1))
    components,n=label(mask);sizes=np.bincount(components.ravel());sizes[0]=0
    return dict(foreground_pixels=count,mask_to_projected_box_area=count/((x1-x0)*(y1-y0)),
        outside_gt_box_fraction=1-float(inside.mean()),largest_component_fraction=float(sizes.max()/count),
        component_count=n,foreground_width=int(xx.max()-xx.min()+1),foreground_height=int(yy.max()-yy.min()+1))


def reject_reasons(metrics, sam_score):
    reasons=[]
    if not math.isfinite(sam_score) or sam_score<.88:reasons.append('low_SAM_confidence')
    if metrics['foreground_pixels']<200:reasons.append('insufficient_foreground_pixels')
    if not .08<=metrics['mask_to_projected_box_area']<=1.10:reasons.append('mask_area_inconsistent_with_GT_box')
    if metrics['outside_gt_box_fraction']>.12:reasons.append('mask_spills_outside_GT_box')
    if metrics['largest_component_fraction']<.97:reasons.append('fragmented_foreground')
    if metrics['foreground_width']<20 or metrics['foreground_height']<15:reasons.append('insufficient_foreground_extent')
    return reasons


def automatic_source_support_reasons(metrics):
    """New machine-admitted sources need substantial real foreground, not only a big GT box."""
    reasons=[]
    if metrics['foreground_pixels']<8000:reasons.append('automatic_source_insufficient_foreground_detail_area')
    if metrics['foreground_width']<80 or metrics['foreground_height']<60:
        reasons.append('automatic_source_insufficient_foreground_extent')
    return reasons


def check(batch, output):
    preparation=batch/'preparation.json'
    if preparation.exists() and read(preparation)['status']!='ready_for_mask_review':
        raise ValueError('Segmentation did not complete; source quality decisions are not available')
    output.mkdir(parents=True,exist_ok=True)
    checker=output/'checker_snapshot.py'
    source=Path(__file__).read_bytes()
    if checker.exists() and checker.read_bytes()!=source:
        raise ValueError('Existing checker revision differs; use a new evidence output')
    if not checker.exists():checker.write_bytes(source)
    selected=read(batch/'selected.json');segments={r['review_id']:r for r in read(batch/'segmented_assets.json')}
    decisions=[]
    for row in selected:
        automatic_source=row.get('source_admission_mode')=='automatic_GT_visibility_geometry_and_native_pixels'
        result=segments.get(row['review_id']);candidates=[]
        if result and result['instance_token']!=row['instance_token']:raise ValueError('Mask source identity changed')
        if result:
            for i,v in enumerate(result['views']):
                reasons=[];metrics=None
                if not valid_segment(v):reasons.append('invalid_native_mask_or_crop_mapping')
                else:
                    with Image.open(v['mask_path']) as im:mask=np.asarray(im)>0
                    try:
                        metrics=mask_metrics(mask,v['bbox_xyxy']);reasons+=reject_reasons(metrics,float(v['sam_score']))
                        if automatic_source:reasons+=automatic_source_support_reasons(metrics)
                    except (ValueError,KeyError) as e:reasons.append(str(e))
                candidates.append(dict(view_index=i,sample_data_token=v['sample_data_token'],metrics=metrics,
                    sam_score=v.get('sam_score'),reasons=reasons,rgba_sha256=v.get('sha256'),
                    mask_sha256=v.get('mask_sha256'),source_sha256=v.get('source_sha256')))
        passing=[c for c in candidates if not c['reasons']]
        best=max(passing,key=lambda c:c['sam_score']) if passing else None
        decision=dict(review_id=row['review_id'],instance_token=row['instance_token'],
            decision='accept_for_generation' if best else 'hold_mask_issue_no_retry',
            generation_category=row['category'],review_method='automatic_native_mask_integrity_and_GT_locality_v1',
            visually_reviewed=False,source_review_evidence=row['source_review_evidence'],views=candidates,
            description=('The exact vehicle in the real reference; preserve observed body proportions, wheel count, colour and window layout.'
                if row['category'].startswith('vehicle.') else
                'The exact rigid object in the real reference; preserve silhouette, material, colour, markings, base and observed openings. Do not invent vehicle parts.'),
            note=(('Automatic GT visibility, whole-object framing and native-pixel source proposal; substantial foreground and numerical mask/hash/crop/locality/component checks passed. No individual visual review or semantic quality certification.'
                   if automatic_source else 'Existing explicit GT source admission; numerical mask/hash/crop/locality/component checks passed. No per-asset image inspection claimed.')
                  if best else 'Mask evidence failed or is missing; retain inputs and defer without repair.'),
            source_admission_mode=row.get('source_admission_mode','existing_explicit_source_admission'),
            visible_structure='automatic_GT_and_mask_checks_only' if automatic_source else 'from_existing_explicit_source_admission',
            occlusion='GT_visibility_4_not_pixelwise_occlusion_certification' if automatic_source else 'as_recorded_in_source_review')
        if best:decision.update(view_index=best['view_index'],rgba_sha256=best['rgba_sha256'])
        decisions.append(decision)
    identity=dict(selected=dict(path=str(batch/'selected.json'),sha256=sha(batch/'selected.json')),
        segmentation=dict(path=str(batch/'segmented_assets.json'),sha256=sha(batch/'segmented_assets.json')),
        checker=dict(path=str(checker.resolve()),sha256=sha(checker)))
    accepted=[d for d in decisions if d['decision']=='accept_for_generation']
    seed=int(hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16],16)
    sample=random.Random(seed).sample(accepted,min(3,len(accepted)))
    report=dict(method='automatic_numeric_mask_checks',identity=identity,objects=len(decisions),accepted=len(accepted),
        deferred=len(decisions)-len(accepted),individual_visual_review_required=False,failures_are_not_retried=True,
        limitations='Numeric checks do not prove semantic completeness; use a small random visual sample and record exceptions.',
        random_sample=dict(seed=seed,review_ids=[d['review_id'] for d in sample],status='not_yet_viewed'))
    for name,value in [('mask_checks.json',report),('mask_reviews.json',decisions)]:
        p=output/name
        if p.exists() and read(p)!=value:raise ValueError('Existing batch check changed; use a new evidence revision')
        write(p,value)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(check(a.batch.resolve(),a.output.resolve())))
