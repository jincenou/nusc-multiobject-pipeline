import pytest
from tools.numbered_snapshots import latest_numbered_file


def test_number_order_and_unfinished_snapshots(tmp_path):
    for name in ['automatic_capture_admission98','automatic_capture_admission99',
                 'automatic_capture_admission100','automatic_capture_admission_old999']:
        p=tmp_path/name;p.mkdir();(p/'summary.json').write_text('{}')
    (tmp_path/'automatic_capture_admission101').mkdir()
    assert latest_numbered_file(tmp_path,'automatic_capture_admission','summary.json').parent.name=='automatic_capture_admission100'


def test_missing_completed_snapshot(tmp_path):
    (tmp_path/'automatic_capture_admission01').mkdir()
    with pytest.raises(FileNotFoundError):latest_numbered_file(tmp_path,'automatic_capture_admission','summary.json')
