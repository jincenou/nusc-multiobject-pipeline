import hashlib,json
from pathlib import Path
import pytest
from tools.migrate_full_combination_request import migrate
from tools.continue_prepared_scenes import prepare_delta_launch

def test_preserves_retained_capture_and_replaces_random_subset(tmp_path):
    plan=tmp_path/'plan.json';plan.write_text(json.dumps({'instance_token':'human'}))
    member={'plan':str(plan),'motion':'old','kind':'human'}
    source=tmp_path/'source.json';source.write_text(json.dumps({'bundles':[{'members':[member],'requested_subsets':[['human']]},{'members':[member],'requested_subsets':[]}]}))
    original=source.read_bytes();req=tmp_path/'request.json';req.write_text(json.dumps({'manifest':str(source),'manifest_sha256':hashlib.sha256(original).hexdigest(),'renderer':'render_object_subsets_v7.py'}))
    dest=tmp_path/'job';new=migrate(req,dest);spec=json.loads(new.read_text())
    assert source.read_bytes()==original
    assert spec['combination_policy']=='all_eligible_once'
    assert 'requested_subsets' not in spec['bundles'][0]
    assert spec['bundles'][1]['requested_subsets']==[]
    assert spec['bundles'][0]['members'][0]['motion']!= 'old'
    assert migrate(req,dest)==new


def test_started_request_not_rewritten(tmp_path):
    source=tmp_path/'source.json';source.write_text('{}');req=tmp_path/'q.json';req.write_text(json.dumps({'manifest':str(source),'manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}));dest=tmp_path/'job';dest.mkdir();(dest/'delta_launch.json').write_text('{}')
    with pytest.raises(ValueError,match='unstarted'):migrate(req,dest)


def test_v9_queue_launch_preserves_reviewed_version_and_manifest(tmp_path):
    source=tmp_path/'source.json'
    source.write_text(json.dumps({'combination_policy':'all_eligible_once','bundles':[]}))
    req=tmp_path/'request.json'
    req.write_text(json.dumps({'manifest':str(source),
        'manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'renderer':'render_object_subsets_v9.py'}))
    before=(source.read_bytes(),req.read_bytes())
    manifest,renderer=prepare_delta_launch(req,tmp_path/'job')
    assert manifest==source and renderer=='render_object_subsets_v9.py'
    assert (source.read_bytes(),req.read_bytes())==before
    assert not (tmp_path/'job').exists()


def test_v9_request_cannot_skip_combination_policy_or_hash_check(tmp_path):
    source=tmp_path/'source.json';source.write_text(json.dumps({'bundles':[]}))
    req=tmp_path/'request.json'
    req.write_text(json.dumps({'manifest':str(source),
        'manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'renderer':'render_object_subsets_v9.py'}))
    with pytest.raises(ValueError,match='all_eligible_once'):
        prepare_delta_launch(req,tmp_path/'job')
    source.write_text(json.dumps({'combination_policy':'all_eligible_once','bundles':[]}))
    with pytest.raises(ValueError,match='manifest changed'):
        prepare_delta_launch(req,tmp_path/'job')
