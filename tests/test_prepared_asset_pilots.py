import json
from tools.plan_prepared_asset_pilots import select


def test_source_nearest_selection_reuses_joint_capture_and_existing_times(tmp_path):
    bundles=[]
    for index,timestamp in enumerate([100,200,300]):
        members=[]
        for asset in ['new_a','new_b','old']:
            path=tmp_path/(str(index)+asset+'.json')
            path.write_text(json.dumps(dict(asset_id=asset,instance_token=asset,source_observation=dict(timestamp_us=205),
                rows=[dict(timestamp_us=timestamp)])))
            members.append(dict(plan=str(path),kind='rigid'))
        bundles.append(dict(members=members,requested_subsets=[['new_a']]))
    picked,requested=select(dict(bundles=bundles),{('rigid','new_a'),('rigid','new_b')})
    assert len(picked)==1 and picked[0][0]==1
    assert len(picked[0][1]['members'])==3
    assert len(requested)==2
    assert {x['source_distance_us'] for x in requested}=={5}


def test_unrequested_assets_do_not_trigger_more_pilots(tmp_path):
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(asset_id='old',instance_token='old',rows=[])))
    assert select(dict(bundles=[dict(members=[dict(plan=str(plan),kind='human')])]),set())==([],[])
