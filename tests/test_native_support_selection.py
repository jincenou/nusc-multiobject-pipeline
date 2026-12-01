import hashlib
import json
from pathlib import Path

import pytest

from tools.index_fresh_native_opportunities import choose_native, choose_capture_superset
from tools.native_support_selection import effective_native_root


def selection(tmp_path):
    target=tmp_path/'native04';target.mkdir()
    refs={}
    for key,name in [('summary','summary.json'),('captures','captures.json'),
                     ('readiness','native_readiness.json'),('verification','verification.json')]:
        path=target/name;path.write_text('{}')
        refs[key]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    previous=tmp_path/'native03'
    pointer=tmp_path/'native_support_current.json'
    pointer.write_text(json.dumps(dict(root=str(target),supersedes=[str(previous)],
        state='verified_future_native_support',**refs)))
    return previous,target,pointer


def test_future_work_uses_verified_successor_without_mutating_old_snapshot(tmp_path):
    previous,target,pointer=selection(tmp_path)
    assert effective_native_root(tmp_path,previous)==target
    assert effective_native_root(tmp_path,target)==target
    assert not previous.exists()


def test_unrelated_explicit_snapshot_is_not_redirected(tmp_path):
    selection(tmp_path)
    requested=tmp_path/'independent'
    assert effective_native_root(tmp_path,requested)==requested


def test_changed_native_evidence_cannot_silently_enter_new_contract(tmp_path):
    previous,target,_=selection(tmp_path)
    (target/'native_readiness.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='evidence changed'):
        effective_native_root(tmp_path,previous)


def test_cross_cohort_selection_is_rejected(tmp_path):
    previous,_,pointer=selection(tmp_path)
    p=json.loads(pointer.read_text());p['root']=str(tmp_path.parent/'other')
    pointer.write_text(json.dumps(p))
    with pytest.raises(ValueError,match='scope'):
        effective_native_root(tmp_path,previous)


def test_override_must_already_be_a_valid_scene_proof(tmp_path):
    old=tmp_path/'old.json';new=tmp_path/'new.json'
    old.write_text('{}');new.write_text('{}')
    options=[(old,{'actors':1}),(new,{'actors':2})]
    assert choose_native(options,str(old))[0]==old
    assert choose_native(options,str(old),new)[0]==new
    with pytest.raises(ValueError,match='validated scene proof'):
        choose_native(options,str(old),tmp_path/'unvalidated.json')


def native(tokens,end=10):
    return dict(time_offset=0,actors={t:dict(timestamps=[0,end]) for t in tokens})


def frame(tokens):
    return dict(rigid_candidates=[dict(instance_token=t) for t in tokens],
                exposures=[dict(timestamp_us=t) for t in [1000000,1000100,1000200,1000300,1000400,1000500]])


def test_superset_selection_preserves_all_current_members():
    original=native(['a','b']);more=native(['a','b','c']);tradeoff=native(['a','c','d','e'])
    assert choose_capture_superset(original,[tradeoff],frame('abcde')) is original
    assert choose_capture_superset(original,[more,tradeoff],frame('abcde')) is more


def test_support_must_cover_all_six_asynchronous_exposures():
    original=native(['a']);short=native(['a','b'],end=1.0002)
    assert choose_capture_superset(original,[short],frame('ab')) is original


def test_equal_support_does_not_switch_scene_checkpoint():
    original=native(['a','b']);equal=native(['a','b'])
    assert choose_capture_superset(original,[equal],frame('ab')) is original
