import pytest
from tools.source_screening_state import write,read,sha
from tools.capture_queue_revocation import revoked_queue
from tools.follow_capture_admission import production_state,launch_joint
from tools.run_rigid_dataset_pipeline import run


def revoked_fixture(tmp_path):
    q=tmp_path/'joint01/queue.json'
    spec=tmp_path/'original_spec.json'
    write(q,dict(jobs=[dict(spec=str(spec),spec_sha256='spec-hash',output=str(tmp_path/'capture'))]))
    proof=tmp_path/'proof.json'
    write(proof,dict(queue=dict(path=str(q),sha256=sha(q)),captures=1,published_overlap=[],save_receipts=[],
        incorrect_contracts=[dict(spec=dict(path=str(spec),sha256='spec-hash'),capture_ids=['original-capture'])]))
    write(q.parent/'revocation.json',dict(state='revoked_unpublished_incorrect_member_decisions',queue_sha256=sha(q),
        capture_count=1,unpublished_proof=dict(path=str(proof),sha256=sha(proof))))
    return q,proof


def test_revoked_queue_does_not_count_as_waiting_production_or_relaunch(tmp_path):
    q,proof=revoked_fixture(tmp_path)
    assert revoked_queue(q)['capture_count']==1
    assert production_state(tmp_path)==dict(jobs=0,running_controllers=0)
    with pytest.raises(ValueError,match='Revoked queue'):launch_joint(q,2)
    with pytest.raises(ValueError,match='Revoked unpublished queue'):run(q)


@pytest.mark.parametrize('change',[
    lambda d:d.update(published_overlap=['capture']),
    lambda d:d.update(save_receipts=['receipt']),
    lambda d:d.update(incorrect_contracts=[]),
])
def test_revocation_rejects_published_or_incompletely_accounted_queue(tmp_path,change):
    q,proof=revoked_fixture(tmp_path);d=read(proof);change(d);write(proof,d)
    marker=read(q.parent/'revocation.json');marker['unpublished_proof']['sha256']=sha(proof);write(q.parent/'revocation.json',marker)
    with pytest.raises(ValueError):revoked_queue(q)


def test_changed_queue_or_proof_cannot_reuse_revocation(tmp_path):
    q,proof=revoked_fixture(tmp_path);write(proof,dict(changed=True))
    with pytest.raises(ValueError,match='evidence changed'):revoked_queue(q)
    write(q,dict(jobs=[]))
    with pytest.raises(ValueError,match='changed queue'):revoked_queue(q)
