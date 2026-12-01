import json
from pathlib import Path
import pytest
from tools.merge_prepared_scene_versions import merge,write

CAMS=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']
def make(tmp,name,token,kind='rigid',shift=0):
 root=tmp/name;root.mkdir();checkpoint=tmp/'checkpoint';checkpoint.touch(exist_ok=True)
 cache=root/'captures.captures.pt';cache.touch()
 write(root/'captures.json',dict(scene='scene-test',checkpoint=str(checkpoint),step=30000,train_from_world=[[1]],time_offset=0,sensor_ids={}))
 plan=root/'plan.json';write(plan,dict(instance_token=token,rows=[dict(camera=c,sample_data_token=c+str(shift),timestamp_us=100+i+shift) for i,c in enumerate(CAMS)]))
 manifest=root/'manifest.json';write(manifest,dict(captures=str(cache),motion_export={},bundles=[dict(members=[dict(plan=str(plan),motion=str(root/'motion'),kind=kind)])]))
 return manifest

def test_merge_preserves_same_exposure_multiobject(tmp_path):
 a=make(tmp_path,'a','vehicle');b=make(tmp_path,'b','person','human')
 m,e=merge([a,b,a]);assert len(m['bundles'])==1
 assert len(m['bundles'][0]['members'])==2
 assert e['mixed_human_rigid_groups']==1

def test_nearby_exposures_are_not_falsely_combined(tmp_path):
 a=make(tmp_path,'a','vehicle');b=make(tmp_path,'b','person','human',shift=1)
 m,e=merge([a,b]);assert len(m['bundles'])==2
 assert e['multiobject_groups']==0

def test_conflicting_same_instance_plan_rejected(tmp_path):
 a=make(tmp_path,'a','vehicle');b=make(tmp_path,'b','vehicle')
 p=b.parent/'plan.json';v=json.loads(p.read_text());v['changed_pose']=True;write(p,v)
 with pytest.raises(ValueError,match='Conflicting plans'):merge([a,b])

def test_different_scene_coordinate_system_rejected(tmp_path):
 a=make(tmp_path,'a','vehicle');b=make(tmp_path,'b','person')
 p=b.parent/'captures.json';v=json.loads(p.read_text());v['time_offset']=2;write(p,v)
 with pytest.raises(ValueError,match='coordinate systems'):merge([a,b])


def test_explicit_reuse_policy_keeps_whole_existing_instance_version(tmp_path):
 a=make(tmp_path,'z_existing','vehicle');b=make(tmp_path,'a_new','vehicle')
 p=b.parent/'plan.json';v=json.loads(p.read_text());v['changed_pose']=True;write(p,v)
 c=make(tmp_path,'c_person','person','human')
 m,e=merge([a,b,c],prefer_existing_instances=True)
 members=m['bundles'][0]['members']
 assert {x['plan'] for x in members}=={str(a.parent/'plan.json'),str(c.parent/'plan.json')}
 assert e['instance_version_choices'][0]['selected_source']==str(a)
 assert e['instance_version_choices'][0]['alternative_source']==str(b)
 assert e['mixed_human_rigid_groups']==1
 # A later exposure in another version cannot silently change the asset mid-track.
 d=make(tmp_path,'d_later','vehicle',shift=100)
 merged,ev=merge([a,d],prefer_existing_instances=True)
 assert len(merged['bundles'])==1
 assert len(ev['instance_version_choices'])==1


def test_review_evidence_survives_merge_and_cannot_change(tmp_path):
 from tools.merge_prepared_scene_versions import sha
 a=make(tmp_path,'a','vehicle');b=make(tmp_path,'b','person','human')
 proof=b.parent/'review.json';write(proof,dict(decision='reuse',instance_token='person'))
 spec=json.loads(b.read_text());spec['preparation_reviews']=[dict(path=str(proof),sha256=sha(proof))];write(b,spec)
 manifest,_=merge([a,b]);assert manifest['preparation_reviews']==spec['preparation_reviews']
 write(proof,dict(decision='changed'))
 with pytest.raises(ValueError,match='Changed preparation review'):merge([a,b])
