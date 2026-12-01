import pytest
from tools.rigid_capture_support import CAMERAS, select_supported_capture


def group(start, native_start=None):
    return [dict(camera=c, timestamp_us=start+i, native_time=(start if native_start is None else native_start)+i)
            for i,c in enumerate(sorted(CAMERAS))]


def test_source_camera_supported_but_other_camera_outside_uses_next_real_group():
    key, evidence = select_supported_capture([('source', group(99)), ('next', group(105)), ('far', group(120))],
                                             101, (100, 130), (100, 130))
    assert key == 'next'
    assert evidence['exposures'] == group(105)
    assert evidence['distance_us'] == 4


def test_official_and_native_intervals_both_required():
    key, _ = select_supported_capture([('native_outside', group(105, 99)), ('official_outside', group(99, 105)),
                                       ('both', group(110, 110))], 101, (100, 120), (100, 120))
    assert key == 'both'


def test_never_pad_missing_camera_or_extrapolate():
    with pytest.raises(ValueError, match='No complete physical capture'):
        select_supported_capture([('partial', group(110)[:5]), ('outside', group(116))],
                                 110, (100, 120), (100, 120))
