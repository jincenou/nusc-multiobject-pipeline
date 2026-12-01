import json
from pathlib import Path
import pytest
from tools.prepare_continuation_publication import prepare, sha, write


def fixture(tmp_path):
    root=tmp_path/'run'; scene='scene-test'
    config=tmp_path/'config.json'; write(config,dict(run_root=str(root),excluded_scenes=['scene-0012']))
    manifest=root/'scenes'/scene/'manifest.json';write(manifest,dict(bundles=[]))
    render=root/'continuation'/scene/'full'
    write(render/'status.json',dict(state='finished_candidates',counters=dict(failed=0,completed=1,resumed=0)))
    write(render.parent/'approval.json',dict(approved=True,manifest_sha256=sha(manifest)))
    audit=render/'groups/group1/audit.json';write(audit,dict(scene=scene))
    dest=root/'integrity_audits'/scene/'snapshot1'
    report=dest/'report.json';write(report,dict(results=[]))
    write(dest/'snapshot.json',dict(manifest_sha256=sha(manifest),audits=[[str(audit),sha(audit)]]))
    write(dest/'receipt.json',dict(state='checked',report=str(report),report_sha256=sha(report)))
    return config,root,scene


def test_frozen_bridge_does_not_publish(tmp_path):
    config,root,scene=fixture(tmp_path);out=tmp_path/'frozen'
    assert len(prepare(config,[scene],out))==1
    state=json.loads((out/'preparation.json').read_text())
    assert state['published'] is False
    assert state['state']=='awaiting_final_output_visual_review'
    assert not (out/'current').exists()


@pytest.mark.parametrize('fault',['running','changed_group','excluded'])
def test_no_snapshot_for_incomplete_or_changed_evidence(tmp_path,fault):
    config,root,scene=fixture(tmp_path);out=tmp_path/'frozen'
    if fault=='running':
        path=root/'continuation'/scene/'full/status.json';value=json.loads(path.read_text());value['state']='running';write(path,value)
    elif fault=='changed_group':
        write(root/'continuation'/scene/'full/groups/group1/audit.json',dict(changed=True))
    else: scene='scene-0012'
    with pytest.raises(ValueError):prepare(config,[scene],out)
    assert not out.exists()


@pytest.mark.parametrize('changed',[False,True])
def test_basic_admission_is_bound_to_pilot(tmp_path,changed):
    config,root,scene=fixture(tmp_path)
    c=json.loads(config.read_text());c['admission_mode']='prepared_and_pilot_pass';write(config,c)
    folder=root/'continuation'/scene
    (folder/'approval.json').unlink()
    recipe=folder/'pilot/recipe.json';write(recipe,dict(version=4))
    write(folder/'admission.json',dict(mode='prepared_and_pilot_pass',
        manifest_sha256=sha(root/'scenes'/scene/'manifest.json'),pilot_recipe_sha256=sha(recipe)))
    if changed:
        write(recipe,dict(changed=True))
        with pytest.raises(ValueError):prepare(config,[scene],tmp_path/'frozen')
    else:
        assert len(prepare(config,[scene],tmp_path/'frozen'))==1
        assert json.loads((tmp_path/'frozen/preparation.json').read_text())['training_quality_certified'] is False
