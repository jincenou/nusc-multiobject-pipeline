import copy
from pathlib import Path
import pytest

from tools.source_screening_state import read,write,sha
import tools.save_completed_rigid_batch as saving
from test_rigid_temporal_v2 import window


def setup_batch(tmp_path,monkeypatch,bad=None,held_after_audit=None):
    ledger=tmp_path/'ledger.json';write(ledger,dict(clips=[]))
    rows={};folders=[];calls=dict(audit=0,publish=0,validation={})
    for i in range(3):
        folder=tmp_path/f'capture{i}';folder.mkdir();folders.append(folder)
        contract=window(start=i*10,count=1,name=f'c{i}')
        spec=dict(temporal_contract=contract,retained_times_ledger=str(ledger))
        write(folder/'spec.json',spec)
        manifest=dict(scene='scene-test',captures='/same/cache',raw='/same/raw',combination_policy='all_eligible_once',
            asset_input_spec=saving.link(folder/'spec.json'),bundles=[dict(members=[],id=i)])
        write(folder/'manifest.json',manifest)
        path=folder/'pilot/groups/group/audit.json';write(path,dict(id=i))
        write(folder/'pilot_receipt.json',dict(finished=True))
        rows[folder]=dict(folder=folder,manifest=manifest,spec=spec,contract=contract,paths=[path])
    dataset=tmp_path/'dataset';dataset.mkdir()
    batch=tmp_path/'batch';production=tmp_path/'production';previous=tmp_path/'previous'
    def completed(folder):
        calls['validation'][folder]=calls['validation'].get(folder,0)+1
        if held_after_audit is not None and folder==folders[held_after_audit] and calls['audit']:
            raise ValueError('Current asset is held')
        return copy.deepcopy(rows[folder])
    def audit(manifest,paths,source,output,final_input_only):
        import fcntl
        # Prove the expensive audit runs without holding the shared append lock.
        with (dataset/'.append.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        calls['audit']+=1
        result=dict(manifest=str(manifest),manifest_sha256=sha(manifest),results=[
            dict(audit=str(p),audit_sha256=sha(p),status='invalid_evidence' if bad is not None and p==rows[folders[bad]]['paths'][0] else saving.PASS)
            for p in paths])
        write(output,result);return result
    def publish(folder,prev,prod,data,manifest,report,paths,integrity,saved_ledger,clips):
        calls['publish']+=1;calls['published_contracts']=read(ledger)['clips'];calls['published_manifest']=manifest
        assert prev==previous
        metadata=tmp_path/'version/publication.json';write(metadata,dict(groups=len(paths)))
        receipt=dict(publication=saving.link(metadata),dataset_version=str(metadata.parent),
            clip_refs=[saving.link(p) for p in clips],new_groups=len(paths))
        write(prod/'publication.json',receipt);return receipt
    import tools.audit_subset_locality as auditor
    monkeypatch.setattr(saving,'completed_render',completed)
    monkeypatch.setattr(auditor,'audit',audit)
    monkeypatch.setattr(saving,'publish_validated',publish)
    monkeypatch.setattr(saving,'latest_production',lambda dataset,previous:Path(previous))
    monkeypatch.setattr(saving,'reserve',lambda p:None)
    args=(folders,batch,previous,production,dataset)
    return args,rows,calls


def test_one_audit_publication_preserves_three_independent_contracts(tmp_path,monkeypatch):
    args,rows,calls=setup_batch(tmp_path,monkeypatch)
    result=saving.save_batch(*args)
    assert calls['audit']==calls['publish']==1
    assert len(result['saved'])==3 and not result['deferred']
    assert [c['clip_id'] for c in calls['published_contracts']]==['c0','c1','c2']
    assert len(calls['published_manifest']['source_input_specs'])==3
    for folder,row in rows.items():
        assert read(folder/'save_receipt.json')['new_groups']==1
        retained=read(folder/'retained_clip.json')
        assert all(retained[k]==v for k,v in row['contract'].items())
        assert len(read(folder/'save_evidence/integrity.json')['results'])==1
    # Recover a missing post-publication receipt; neither recheck nor republish.
    (args[0][1]/'save_receipt.json').unlink()
    again=saving.save_batch(*args)
    assert again['saved']==result['saved']
    assert calls['audit']==calls['publish']==1


@pytest.mark.parametrize('failure',['integrity','new_hold'])
def test_failed_capture_is_preserved_without_shrinking_other_members(tmp_path,monkeypatch,failure):
    args,rows,calls=setup_batch(tmp_path,monkeypatch,**({'bad':1} if failure=='integrity' else {'held_after_audit':1}))
    result=saving.save_batch(*args)
    assert calls['audit']==calls['publish']==1
    assert len(result['saved'])==2 and str(args[0][1]) in result['deferred']
    assert not (args[0][1]/'save_receipt.json').exists()
    assert [c['clip_id'] for c in calls['published_contracts']]==['c0','c2']
    assert [c['captures'] for c in calls['published_contracts']]==[rows[p]['contract']['captures'] for p in (args[0][0],args[0][2])]


def test_duplicate_physical_capture_cannot_reach_audit_or_publication(tmp_path,monkeypatch):
    args,rows,calls=setup_batch(tmp_path,monkeypatch)
    rows[args[0][1]]['contract']['captures']=copy.deepcopy(rows[args[0][0]]['contract']['captures'])
    with pytest.raises(ValueError):saving.save_batch(*args)
    assert calls['audit']==calls['publish']==0


def test_changed_audit_binding_prevents_publication_on_resume(tmp_path,monkeypatch):
    args,rows,calls=setup_batch(tmp_path,monkeypatch)
    def stop(*args,**kwargs):raise RuntimeError('Before publication')
    monkeypatch.setattr(saving,'latest_production',stop)
    with pytest.raises(RuntimeError):saving.save_batch(*args)
    write(rows[args[0][0]]['paths'][0],dict(changed=True))
    with pytest.raises(ValueError,match='input evidence changed'):saving.save_batch(*args)
    assert calls['audit']==1 and calls['publish']==0
