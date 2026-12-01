from pathlib import Path
import pytest
from tools.scene_heading_overrides import apply,put,read,sha

def test_reviewed_halfturn_preserves_positions_and_timestamps(tmp_path):
 p=tmp_path/'source/plan.json';put(p,dict(instance_token='instance',asset_id='asset',rows=[dict(timestamp_us=123,world_from_native=[[2,0,0,5],[0,2,0,6],[0,0,2,7],[0,0,0,1]])]));motion=p.parent/'motion';put(motion/'manifest.json',dict(plan_sha256=sha(p),rows=[dict(path='unchanged.npz',timestamp_us=123)]))
 review=tmp_path/'review.json';put(review,dict(approved=True));rule=dict(scene='scene-test',instance_token='instance',asset_id='asset',yaw_degrees=180,review=str(review),review_sha256=sha(review));put(tmp_path/'heading_overrides.json',[rule]);spec=dict(bundles=[dict(members=[dict(kind='rigid',plan=str(p),motion=str(motion))])]);before=sha(p)
 result,proof=apply(spec,'scene-test',tmp_path);member=result['bundles'][0]['members'][0];row=read(member['plan'])['rows'][0]
 assert row['world_from_native']==[[-2,0,0,5],[0,-2,0,6],[0,0,2,7],[0,0,0,1]]
 assert row['timestamp_us']==123 and sha(p)==before
 assert read(Path(member['motion'])/'manifest.json')['rows']==read(motion/'manifest.json')['rows']
 assert proof[0]['matched_plans']==1
 assert apply(spec,'scene-test',tmp_path)==(result,proof)
 with pytest.raises(ValueError):apply(result,'scene-test',tmp_path)
 review.write_text('{}')
 with pytest.raises(ValueError):apply(spec,'scene-test',tmp_path)
