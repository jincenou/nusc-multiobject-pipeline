import pytest
from tools.export_fresh_temporal_windows import window_partition


def frame(i,key='same',timestamp=None):
    t=i*100000 if timestamp is None else timestamp
    return dict(capture_id=str(i),scene='scene',split='train',timestamp_us=t,
                sequence_key=key,camera_timestamps_us={c:t+c for c in range(6)})


def test_real_frames_are_partitioned_once_without_padding_or_looping():
    rows=[frame(i) for i in range(23)]
    chunks=window_partition(rows)
    assert [len(c) for c in chunks]==[10,10,3]
    assert [f['capture_id'] for c in chunks for f in c]==[str(i) for i in range(23)]


def test_a_single_reused_camera_exposure_splits_the_sequence():
    rows=[frame(0),frame(1),frame(2)]
    rows[1]['camera_timestamps_us'][5]=rows[0]['camera_timestamps_us'][5]
    assert [len(c) for c in window_partition(rows)]==[1,2]


def test_membership_or_asset_or_model_change_and_large_gap_split():
    rows=[frame(0),frame(1,key='new_members'),frame(2,key='new_members'),
          frame(3,key='new_model'),frame(4,key='new_model',timestamp=2000000)]
    assert [len(c) for c in window_partition(rows)]==[1,2,1,1]


def test_duplicate_physical_capture_is_an_error():
    with pytest.raises(ValueError,match='Duplicate physical capture'):
        window_partition([frame(0),frame(0)])


def test_window_cannot_exceed_ten_real_frames():
    with pytest.raises(ValueError,match='limits'):
        window_partition([frame(0)],max_frames=11)


def test_scene_and_training_split_are_never_crossed():
    first,second,third=frame(0),frame(1),frame(2)
    second['split']='val'
    third['scene']='another_scene'
    assert all(len(c)==1 for c in window_partition([first,second,third]))
