from tools.plan_rigid_timeline_windows import partition


def frames(counts):
    return [dict(capture_id=f'capture-{i}',timestamp_us=i*100000,
                 members=list(range(n)),quality_score=n) for i,n in enumerate(counts)]


def test_full_long_sequence_partitioned_without_instance_lifetime_cap():
    source=frames([2]*31)
    windows,unused=partition(source)
    assert not unused
    assert sum(len(w['frames']) for w in windows)==31
    assert all(1<=len(w['frames'])<=10 for w in windows)
    for w in windows:
        ids=[f['capture_id'] for f in w['frames']]
        assert ids.index(w['center_capture_id']) in {(len(ids)-1)//2,len(ids)//2}
    assert [f['capture_id'] for w in windows for f in w['frames']]==[f['capture_id'] for f in source]


def test_single_and_short_windows_need_no_long_anchor():
    for count in [1,2,3,5]:
        windows,unused=partition(frames([2]*count))
        assert not unused and len(windows)==1 and len(windows[0]['frames'])==count


def test_natural_member_changes_do_not_break_window():
    windows,unused=partition(frames([1,2,3,2,1]))
    assert not unused and len(windows)==1
    assert [len(f['members']) for f in windows[0]['frames']]==[1,2,3,2,1]


def test_gap_and_retained_outputs_split_work_without_duplication():
    source=frames([2]*7)
    source[3]['already_retained']=True
    for f in source[5:]:f['timestamp_us']+=1000000
    windows,unused=partition(source)
    assert [len(w['frames']) for w in windows]==[3,1,2]
    assert unused==[dict(capture_id='capture-3',reason='already_retained_reuse_output')]


def test_low_count_and_empty_intervals_get_explicit_dispositions():
    source=frames([0,1,0,2,1,1,1,0])
    windows,unused=partition(source)
    assert windows and all(len(next(f for f in w['frames'] if f['capture_id']==w['center_capture_id'])['members'])>=2 for w in windows)
    assert sum(len(w['frames']) for w in windows)+len(unused)==len(source)
    assert any(u['reason']=='fewer_than_two_candidate_rigids_at_reference' for u in unused)
