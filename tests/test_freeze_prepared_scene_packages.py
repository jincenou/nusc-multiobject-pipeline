import json
from tools.freeze_prepared_scene_packages import freeze, sha, write


def fixture(tmp_path):
    a=tmp_path/'audit'; source=tmp_path/'source.json'; review=tmp_path/'review.json'
    members=[]
    for token in ['a','b']:
        p=tmp_path/(token+'.json');write(p,dict(instance_token=token,asset_id='asset-'+token))
        members.append(dict(plan=str(p),kind='rigid'))
    write(source,dict(bundles=[dict(members=members,requested_subsets=[['a'],['b']])],requested_subsets=[['a']]))
    write(a/'scenes/scene-0003/preparation.json',dict(state='dependencies_present',scene='scene-0003',source_version='v',source_manifest=str(source),source_manifest_sha256=sha(source)))
    write(review,dict(instance_exclusions=[dict(scene='scene-0003',instance_token='b',reason='heading')],group_exclusions=[],scene_exclusions={}))
    return a,review


def test_freeze_keeps_one_combination_and_exclusions(tmp_path):
    a,r=fixture(tmp_path);out=tmp_path/'out';freeze(a,r,out)
    m=json.loads((out/'scenes/scene-0003/manifest.json').read_text())
    assert m['combination_policy']=='all_eligible_once'
    assert len(m['bundles'])==1 and len(m['bundles'][0]['members'])==1
    assert 'requested_subsets' not in m and 'requested_subsets' not in m['bundles'][0]
    assert json.loads((out/'queue.json').read_text())['new_asset_generation'] is False


def test_scene_exclusion_cannot_be_reintroduced(tmp_path):
    a,r=fixture(tmp_path);d=json.loads(r.read_text());d['scene_exclusions']={'scene-0003':'excluded'};write(r,d)
    out=tmp_path/'out';freeze(a,r,out)
    assert json.loads((out/'queue.json').read_text())['scenes']==[]


def test_object_time_exclusion_keeps_nearby_times_other_members_and_humans(tmp_path):
    a,r=fixture(tmp_path)
    write(r,dict(instance_exclusions=[],group_exclusions=[],scene_exclusions={}))
    cameras=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']
    bundles=[];far_exposures=[]
    for frame in ['far','near']:
        members=[]
        for token,kind in [('a','rigid'),('b','rigid'),('h','human')]:
            rows=[dict(camera=c,sample_data_token=frame+c,timestamp_us=i+100) for i,c in enumerate(cameras)]
            plan=tmp_path/(frame+token+'.json');write(plan,dict(instance_token=token,asset_id='asset-'+token,rows=rows))
            members.append(dict(plan=str(plan),kind=kind))
        bundles.append(dict(members=members))
        if frame=='far':
            far_exposures=[[x['camera'],x['sample_data_token'],x['timestamp_us']] for x in rows]
    source=tmp_path/'source.json';write(source,dict(bundles=bundles))
    report=a/'scenes/scene-0003/preparation.json';data=json.loads(report.read_text());data['source_manifest_sha256']=sha(source);write(report,data)
    policy=tmp_path/'time_review.json'
    write(policy,dict(object_time_exclusions=[dict(scene='scene-0003',instance_token=t,exposures=far_exposures,reason='small_distant') for t in ['a','h']]))
    out=tmp_path/'out';freeze(a,r,out,policy)
    result=json.loads((out/'scenes/scene-0003/manifest.json').read_text())
    tokens=[[json.loads(open(m['plan']).read())['instance_token'] for m in b['members']] for b in result['bundles']]
    assert tokens==[['b','h'],['a','b','h']]
    evidence=json.loads((out/'scenes/scene-0003/evidence.json').read_text())
    assert len(evidence['excluded_object_times'])==1
    assert evidence['object_time_review_sha256']==sha(policy)


def test_global_scene_exclusion_survives_deleted_dependencies(tmp_path, monkeypatch):
    import tools.freeze_prepared_scene_packages as module
    a, r = fixture(tmp_path)
    monkeypatch.setattr(module, 'excluded_scenes', lambda: {'scene-0003': 'user deletion'})
    (tmp_path/'source.json').unlink()
    out = tmp_path/'out'
    freeze(a, r, out)
    assert json.loads((out/'queue.json').read_text())['scenes'] == []
