import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.capacity_generation_adoption import terminal_guard_code, wait_for_adopted_guard, validate_adoption
from tools.source_screening_state import sha


def save(path, data):
    path.write_text(json.dumps(data))
    return dict(path=str(path), sha256=sha(path))


def fixture(tmp_path):
    guard=dict(pid=456, start_ticks='123', command=['python','guard'])
    parent=dict(pid=123, start_ticks='99', command=['python','dispatcher'])
    route=save(tmp_path/'asset_routes.json', {'assets':[]})
    entry=dict(batch=str(tmp_path), routes_sha256=route['sha256'])
    source=save(tmp_path/'queue.json', dict(batches=[entry]))
    launch=save(tmp_path/'launch.json',guard)
    proof=dict(state='prepared_parent_only_handoff',batch=str(tmp_path),gpus=[6],guard=guard,
               original_parent=parent,source_queue=source,batch_launch=launch,generation_not_repeated=True)
    entry['adopt_guard']=save(tmp_path/'proof.json',proof)
    return entry,proof


def test_proof_matches_original_batch_and_guard(tmp_path):
    entry,proof=fixture(tmp_path)
    assert validate_adoption(entry,tmp_path,[6])==proof
    with pytest.raises(AssertionError):validate_adoption(entry,tmp_path,[5])


def test_changed_original_launch_refuses_adoption(tmp_path):
    entry,_=fixture(tmp_path)
    save(tmp_path/'launch.json',dict(pid=999))
    with pytest.raises(AssertionError):validate_adoption(entry,tmp_path,[6])


def test_live_parent_cannot_be_replaced_twice(tmp_path):
    _,proof=fixture(tmp_path)
    with patch('tools.capacity_generation_adoption.process_matches',return_value=True):
        with pytest.raises(AssertionError):wait_for_adopted_guard(tmp_path,proof,lambda *a,**k:None)


@pytest.mark.parametrize('stage,expected',[('generation_failed',1),('generation_running',1),('disk_reserve_stop',75)])
def test_missing_guard_never_restarts_generation(tmp_path,stage,expected):
    _,proof=fixture(tmp_path)
    save(tmp_path/'guard_status.json',dict(pid=456,gpus=[6],stage=stage))
    with patch('tools.capacity_generation_adoption.process_matches',return_value=False):
        assert wait_for_adopted_guard(tmp_path,proof,lambda *a,**k:None)==expected


def test_completed_previews_required(tmp_path):
    _,proof=fixture(tmp_path)
    save(tmp_path/'guard_status.json',dict(pid=456,gpus=[6],stage='completed_pending_direct_geometry_review'))
    save(tmp_path/'batch_status.json',dict(stage='generated_pending_geometry_and_insertion_review'))
    save(tmp_path/'asset_review_status.json',dict(returncode=0))
    assert terminal_guard_code(tmp_path,proof)==0
    save(tmp_path/'asset_review_status.json',dict(returncode=1))
    with pytest.raises(AssertionError):terminal_guard_code(tmp_path,proof)


def test_waits_for_same_guard_then_uses_its_receipt(tmp_path):
    _,proof=fixture(tmp_path)
    save(tmp_path/'guard_status.json',dict(pid=456,gpus=[6],stage='completed_pending_direct_geometry_review'))
    save(tmp_path/'batch_status.json',dict(stage='generated_pending_geometry_and_insertion_review'))
    save(tmp_path/'asset_review_status.json',dict(returncode=0))
    calls=[]
    with patch('tools.capacity_generation_adoption.process_matches',side_effect=[False,True,False]), patch('tools.capacity_generation_adoption.time.sleep'):
        assert wait_for_adopted_guard(tmp_path,proof,lambda *a,**k:calls.append(k))==0
    assert len(calls)==1 and calls[0]['child_pid']==456 and calls[0]['adopted_existing_guard']
