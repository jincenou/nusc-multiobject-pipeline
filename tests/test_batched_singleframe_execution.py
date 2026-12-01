import copy
import pytest
from tools.source_screening_state import write,sha
from tools.batched_singleframe_execution import group_singleframes,merged_manifest,link_group
from temporal_subsets import plan_temporal_subsets
from test_rigid_temporal_v2 import window


def job(tmp_path,n,scene='scene-test',count=1):
    contract=window(start=n*10,count=count,name=f'w{n}')
    for c in contract['captures']:c['scene']=scene
    path=tmp_path/f'spec{n}.json'
    write(path,dict(temporal_contract=contract,captures='/cache/'+scene,raw='/raw'))
    return dict(spec=str(path),spec_sha256=sha(path),output=str(tmp_path/f'out{n}'),gpu=0)


def test_render_batches_never_merge_scenes_or_temporal_clips(tmp_path):
    jobs=[job(tmp_path,n) for n in range(4)]
    jobs+=[job(tmp_path,4,scene='another'),job(tmp_path,5,scene='another',count=3),job(tmp_path,6,scene='another')]
    groups=group_singleframes(jobs,3)
    assert list(map(len,groups))==[3,1,1,1,1]
    assert [j['spec'] for g in groups for j in g]==[j['spec'] for j in jobs]


def manifest(j):
    from tools.source_screening_state import read
    spec=read(j['spec'])
    return dict(scene=spec['temporal_contract']['captures'][0]['scene'],captures=spec['captures'],raw=spec['raw'],
        combination_policy='all_eligible_once',bundles=[dict(members=[])],asset_input_spec=dict(path=j['spec'],sha256=j['spec_sha256']))


def test_merged_manifest_keeps_every_original_contract_and_rejects_duplicates(tmp_path):
    jobs=[job(tmp_path,n) for n in range(2)];manifests=[manifest(j) for j in jobs]
    combined=merged_manifest(manifests)
    assert len(combined['bundles'])==2 and combined['independent_capture_contracts']
    assert combined['source_input_specs']==[m['asset_input_spec'] for m in manifests]
    assert 'asset_input_spec' not in combined
    with pytest.raises(ValueError,match='Duplicate physical capture'):merged_manifest([manifests[0]]*2)
    other=copy.deepcopy(manifests[1]);other['captures']='/different'
    with pytest.raises(ValueError,match='different scene'):merged_manifest([manifests[0],other])


def test_batch_planning_preserves_singleframe_temporal_identity():
    captures=[dict(capture_id=f'c{i}',timestamp_us=1_000_000+i*100_000,supported_instances=['a','b']) for i in range(3)]
    kwargs=dict(scene='scene-test',seed=20261125,additional_budget=0,combination_policy='all_eligible_once')
    batch=plan_temporal_subsets(captures,max_gap_us=1,**kwargs)
    singles=[plan_temporal_subsets([c],max_gap_us=600000,**kwargs)[0] for c in captures]
    assert batch==singles


def test_adoption_hardlinks_exact_files_and_rejects_changed_output(tmp_path):
    source=tmp_path/'source';source.mkdir();(source/'image.png').write_bytes(b'image')
    dest=tmp_path/'destination';link_group(source,dest)
    assert (source/'image.png').stat().st_ino==(dest/'image.png').stat().st_ino
    # Replace destination rather than modifying the shared inode.
    (dest/'image.png').unlink();(dest/'image.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='differs'):link_group(source,dest)
