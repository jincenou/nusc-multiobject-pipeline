import copy
from unittest.mock import patch

import pytest

from tools import source_screening_state as state
from tools.rigid_episode_index import build_episode_index
from tools.publish_production_dataset import validate_retained_clip_contract, FileVerifier


def window(start=0, count=1, name='window', members=('a'*32, 'b'*32)):
    frames=[]
    for i in range(start, start+count):
        timestamp=1_000_000+i*100_000
        frames.append(dict(scene='scene-test', timestamp_us=timestamp,
            exposures=[dict(camera=c, sample_data_token=f'{c}-{i}', timestamp_us=timestamp)
                       for c in sorted(state.CAMERAS)],
            members=list(members), eligible_instances=list(members)))
    return dict(clip_id=name, temporal_contract_version=2, source_track='rigid',
        episode_id='scene-test:process', captures=frames,
        instance_categories={t:'vehicle.car' for t in members},
        center_capture_id=state.capture_identity(frames[(count-1)//2]),
        sampling_validation=dict(status='validated', evidence='actual source/output motion review', maximum_gap_us=150000))


def groups(clips):
    result=[]
    for clip in clips:
        for f in clip['captures']:
            key=state.capture_identity(f)
            result.append(dict(group_id=key, scene=f['scene'], split='train', instance_tokens=f['members'],
                views=[dict(v, exposure_id=v['sample_data_token']) for v in f['exposures']]))
    return result


def test_same_asset_can_cover_more_than_ten_times_across_windows(tmp_path):
    clips=[window(0,10,'first'), window(10,10,'second'), window(20,1,'tail')]
    ledger=tmp_path/'ledger.json'
    state.commit_clips(ledger, clips[:1])
    result=state.commit_clips(ledger, clips[1:])
    assert result['schema_version']==2
    assert result['counts']=={'a'*32:21, 'b'*32:21}
    assert len(result['captures'])==21
    assert result['maximum_retained_times_per_real_instance'] is None
    assert state.commit_clips(ledger, clips)['counts']==result['counts']


def test_single_time_two_objects_valid_without_anchor_duration():
    assert state.validate_plan([window()])['counts']=={'a'*32:1, 'b'*32:1}


@pytest.mark.parametrize('count',[0,11])
def test_each_window_still_has_one_to_ten_real_times(count):
    clip=window()
    clip['captures']=window(0,11)['captures'][:count] if count else []
    with pytest.raises(ValueError, match='1..10'):
        state.validate_plan([clip])


@pytest.mark.parametrize('mutation,match',[
    (lambda c:c.update(source_track='human'), 'rigid-only'),
    (lambda c:c['instance_categories'].update({'a'*32:'human.pedestrian.adult'}), 'rigid source category'),
    (lambda c:c['instance_categories'].pop('a'*32), 'rigid source category'),
    (lambda c:c.update(temporal_contract_version=3), 'Unknown temporal'),
    (lambda c:c['captures'][0]['eligible_instances'].append('c'*32), 'all eligible'),
    (lambda c:c['captures'][0].update(timestamp_us=1_000_001), 'actual front exposure'),
])
def test_reject_wrong_contract_or_membership(mutation,match):
    c=window();mutation(c)
    with pytest.raises(ValueError,match=match):state.validate_plan([c])


def test_no_single_rigid_reference_or_duplicate_alias():
    with pytest.raises(ValueError, match='at least two'):
        state.validate_plan([window(members=['a'*32])])
    with patch.object(state,'identity_aliases',return_value={'b'*32:'a'*32}):
        with pytest.raises(ValueError, match='at least two'):
            state.validate_plan([window()])


def test_capture_and_overlapping_window_duplicates_still_rejected():
    with pytest.raises(ValueError, match='physical capture'):
        state.validate_plan([window(),window(name='renamed')])
    a=window(0,3,'a');a['captures']=a['captures'][::2]
    a['center_capture_id']=state.capture_identity(a['captures'][0])
    a['sampling_validation']['maximum_gap_us']=250000
    with pytest.raises(ValueError,match='overlap in time'):
        state.validate_plan([a,window(1,1,'interleaved')])


def test_explicit_singleframe_policy_fills_an_unpublished_temporal_gap():
    a=window(0,3,'a');a['captures']=a['captures'][::2]
    a['center_capture_id']=state.capture_identity(a['captures'][0])
    a['sampling_validation']['maximum_gap_us']=250000
    single=window(1,1,'gap');single['capture_uniqueness_policy']='physical_capture_once'
    assert len(state.validate_plan([a,single])['captures'])==3
    single['captures']=copy.deepcopy(a['captures'][:1]);single['center_capture_id']=state.capture_identity(single['captures'][0])
    with pytest.raises(ValueError,match='physical capture'):state.validate_plan([a,single])


@pytest.mark.parametrize('count,policy,match',[(2,'physical_capture_once','single real capture'),(1,'unknown','Unknown capture uniqueness')])
def test_explicit_singleframe_policy_is_bounded(count,policy,match):
    c=window(count=count);c['capture_uniqueness_policy']=policy
    with pytest.raises(ValueError,match=match):state.validate_plan([c])


def test_natural_member_changes_remain_one_window():
    c=window(count=3)
    c['captures'][0].update(members=['a'*32],eligible_instances=['a'*32])
    c['captures'][-1].update(members=['b'*32],eligible_instances=['b'*32])
    result=state.validate_plan([c])
    assert result['counts']=={'a'*32:2,'b'*32:2}
    index=build_episode_index({'clips':[c]},groups([c]))
    assert len(index['episodes'][0]['windows'])==1
    assert [len(f['instance_tokens']) for f in index['episodes'][0]['windows'][0]['captures']]==[1,2,1]


def test_legacy_clip_and_new_window_can_share_instance_in_either_order():
    old=window(count=10,members=['a'*32,'b'*32,'c'*32]);old.pop('temporal_contract_version')
    new=window(10,2,'new')
    assert state.validate_plan([old,new])==state.validate_plan([new,old])
    with pytest.raises(ValueError,match='overlaps clips'):
        other=copy.deepcopy(new);other.pop('temporal_contract_version')
        other['captures'][0]['members'].append('c'*32);other['captures'][0]['eligible_instances'].append('c'*32)
        state.validate_plan([old,other])


def test_long_gaps_and_unvalidated_sampling_rejected():
    c=window(count=2);c['sampling_validation']['maximum_gap_us']=50000
    with pytest.raises(ValueError,match='Distant times'):state.validate_plan([c])
    c['sampling_validation']['status']='six_hz_candidate'
    with pytest.raises(ValueError,match='not yet validated'):state.validate_plan([c])


def test_publisher_accepts_complete_cross_window_series_and_indexes_actual_members(tmp_path):
    clips=[window(0,10,'first'),window(10,2,'second')]
    ledger=tmp_path/'ledger.json';result=state.commit_clips(ledger,clips)
    config=dict(retained_times_ledger=dict(path=str(ledger),sha256=state.sha(ledger)))
    gs=groups(clips)
    accepted=[(None,None,g,None) for g in gs]
    receipt=validate_retained_clip_contract(accepted,config,FileVerifier())
    assert receipt['published_captures']==12
    assert receipt['physical_instance_counts']['a'*32]==12
    index=build_episode_index(result,gs)
    windows=index['episodes'][0]['windows']
    assert windows[0]['next_clip_id']=='second'
    assert windows[1]['previous_clip_id']=='first'
    assert sum(len(w['captures']) for w in windows)==12
    assert all(g['retained_window']['episode_id']=='scene-test:process' for g in gs)
    with pytest.raises(ValueError,match='silently drop'):
        validate_retained_clip_contract(accepted[:-1],config,FileVerifier())
    gs[-1]['split']='val'
    with pytest.raises(ValueError,match='cross dataset splits'):build_episode_index(result,gs)
