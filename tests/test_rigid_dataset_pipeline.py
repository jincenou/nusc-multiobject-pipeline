import copy
import fcntl
import pytest
from tools.source_screening_state import write,sha
from tools.run_rigid_dataset_pipeline import validate_queue,process_identity
from tools.run_rigid_dataset_pipeline import acquire_available_gpu
from tools.save_completed_rigid_clip import latest_production,verify_render_membership
from test_rigid_temporal_v2 import window


def test_queue_rejects_duplicate_physical_time_before_launch(tmp_path):
    ledger=tmp_path/'ledger.json';write(ledger,{'clips':[]});jobs=[]
    for i in range(2):
        spec=tmp_path/f'spec{i}.json';write(spec,dict(temporal_contract=window(name=f'w{i}'),retained_times_ledger=str(ledger)))
        jobs.append(dict(spec=str(spec),spec_sha256=sha(spec),output=str(tmp_path/f'out{i}'),gpu=i))
    with pytest.raises(ValueError,match='physical capture'):
        validate_queue(dict(gpus=list(range(8)),jobs=jobs))


def test_queue_accepts_same_instances_in_distinct_windows(tmp_path):
    ledger=tmp_path/'ledger.json';write(ledger,{'clips':[]});jobs=[]
    for i in range(2):
        spec=tmp_path/f'spec{i}.json';write(spec,dict(temporal_contract=window(start=i*10,count=10,name=f'w{i}'),retained_times_ledger=str(ledger)))
        jobs.append(dict(spec=str(spec),spec_sha256=sha(spec),output=str(tmp_path/f'out{i}'),gpu=i))
    assert len(validate_queue(dict(gpus=list(range(8)),jobs=jobs)))==2


def test_latest_publication_is_selected_instead_of_stale_base(tmp_path):
    dataset=tmp_path/'dataset';version=dataset/'versions/new';previous=tmp_path/'old';current=tmp_path/'new'
    write(version/'metadata/evidence/snapshot.json',{'root':str(current)})
    write(current/'publication.json',{'dataset_version':str(version)})
    write(previous/'publication.json',{'dataset_version':str(dataset/'versions/old')})
    (dataset/'current').symlink_to(version)
    assert latest_production(dataset,previous)==current
    write(current/'publication.json',{'dataset_version':str(dataset/'versions/wrong')})
    with pytest.raises(ValueError,match='stale'):latest_production(dataset,previous)


def test_membership_change_fails_before_ledger_commit(tmp_path):
    c=window();f=c['captures'][0];audit=tmp_path/'audit.json'
    payload=dict(scene=f['scene'],views=f['exposures'],instance_tokens=f['members'])
    write(audit,payload);verify_render_membership(c,[audit])
    payload['instance_tokens']=payload['instance_tokens'][:1];write(audit,payload)
    with pytest.raises(ValueError,match='members/exposures'):verify_render_membership(c,[audit])


def test_missing_process_is_not_a_live_wait():
    assert process_identity(999999999) is None


def test_shared_scheduler_skips_busy_and_low_memory_cards(tmp_path):
    busy=(tmp_path/'3.lock').open('a')
    fcntl.flock(busy,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        gpu,lease=acquire_available_gpu([0,3,4],tmp_path,{0:10000,3:48000,4:42000})
        assert gpu==4
        assert acquire_available_gpu([0,3,4],tmp_path,{0:10000,3:48000,4:42000}) is None
        lease.close()
        gpu,lease=acquire_available_gpu([4],tmp_path,{4:42000})
        assert gpu==4
        lease.close()
    finally:busy.close()


def test_saved_queue_reuses_output_without_gpu_capacity_probe(tmp_path,monkeypatch):
    import tools.run_rigid_dataset_pipeline as pipeline
    ledger=tmp_path/'ledger.json';write(ledger,{'clips':[]})
    spec=tmp_path/'spec.json';write(spec,dict(temporal_contract=window(),retained_times_ledger=str(ledger)))
    output=tmp_path/'output';publication=tmp_path/'publication.json';write(publication,{'saved':True})
    write(output/'save_receipt.json',dict(state='saved',publication=dict(path=str(publication),sha256=sha(publication))))
    queue=tmp_path/'queue.json';write(queue,dict(gpus=[0],dataset=str(tmp_path/'dataset'),jobs=[
        dict(spec=str(spec),spec_sha256=sha(spec),output=str(output),gpu=0)]))
    def unexpected_probe(*args,**kwargs):raise AssertionError('Saved output must not reserve a GPU')
    monkeypatch.setattr(pipeline.subprocess,'check_output',unexpected_probe)
    result=pipeline.run(queue,shared_gpus=list(range(8)),maximum_workers=2)
    assert result['reused']==1 and result['saved']==0 and result['deferred']==0


def test_secondary_render_shares_only_with_large_memory_margin_and_one_slot(tmp_path):
    primary=(tmp_path/'3.lock').open('a');fcntl.flock(primary,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        assert acquire_available_gpu([3],tmp_path,{3:12000},6144,24576) is None
        gpu,secondary=acquire_available_gpu([3],tmp_path,{3:32000},6144,24576)
        assert gpu==3 and secondary.name.endswith('shared_render.lock')
        assert acquire_available_gpu([3],tmp_path,{3:32000},6144,24576) is None
        # The original task's primary lease remains held throughout.
        assert acquire_available_gpu([3],tmp_path,{3:48000}) is None
        secondary.close()
    finally:primary.close()


def test_gpu_lease_is_released_before_serialized_publication(tmp_path,monkeypatch):
    import tools.run_rigid_dataset_pipeline as pipeline
    import tools.save_completed_rigid_clip as saving
    spec=tmp_path/'spec.json';write(spec,dict(temporal_contract=window()))
    folder=tmp_path/'output'
    write(folder/'manifest.json',dict(asset_input_spec=dict(path=str(spec),sha256=sha(spec))))
    write(folder/'pilot_receipt.json',dict(state='finished'))
    released=[]
    def save(folder,previous,production,dataset,latest_previous):
        assert released==[True]
        write(production/'publication.json',dict(saved=True))
        return dict(new_groups=1,dataset_version='test-version')
    monkeypatch.setattr(saving,'save',save)
    config=dict(production_root=str(tmp_path/'production'),initial_previous='previous',dataset='dataset',
                release_gpu_for_save=lambda:released.append(True))
    result=pipeline.execute_job(dict(output=str(folder),spec=str(spec),spec_sha256=sha(spec),gpu=0),config,{})
    assert result['state']=='saved'


def test_resource_policy_overlaps_work_without_duplicate_dispatch(tmp_path,monkeypatch):
    import threading
    import tools.run_rigid_dataset_pipeline as pipeline
    from tools.source_screening_state import read
    ledger=tmp_path/'ledger.json';write(ledger,{'clips':[]});jobs=[]
    for i in range(4):
        spec=tmp_path/f'spec{i}.json'
        write(spec,dict(temporal_contract=window(start=i*10,count=10,name=f'w{i}'),retained_times_ledger=str(ledger)))
        jobs.append(dict(spec=str(spec),spec_sha256=sha(spec),output=str(tmp_path/f'out{i}'),gpu=0))
    queue=tmp_path/'joint01/queue.json'
    write(queue,dict(gpus=[0],dataset=str(tmp_path/'dataset'),jobs=jobs))
    policy=tmp_path/'parallel_resource_authorization_20261130.json'
    write(policy,dict(shared_render_minimum_workers_per_queue=2))
    rendezvous=threading.Barrier(2,timeout=5);seen=[];seen_lock=threading.Lock()
    def execute(job,config,env):
        # Two distinct work items must overlap, with each original job visited
        # exactly once. A serialized worker would time out at this barrier.
        with seen_lock:seen.append(job['spec'])
        rendezvous.wait()
        config['release_gpu_for_save']()
        return dict(state='saved',spec=job['spec'],new_groups=1)
    monkeypatch.setattr(pipeline,'execute_job',execute)
    monkeypatch.setattr(pipeline.subprocess,'check_output',lambda *a,**kw:'0, 48000\n1, 48000\n')
    result=pipeline.run(queue,shared_gpus=[0,1],maximum_workers=1)
    assert result['saved']==4 and result['deferred']==0
    assert sorted(seen)==sorted(j['spec'] for j in jobs)
    assert result['maximum_workers']==2 and result['requested_maximum_workers']==1
    assert all(read(queue.parent/f'pipeline/gpu{i}.json')['state']=='finished' for i in range(2))
