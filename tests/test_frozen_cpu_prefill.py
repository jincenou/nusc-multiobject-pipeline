from pathlib import Path
import pytest
from tools.prefill_frozen_rigid_plans import install_if_absent


def test_complete_private_tree_is_published_atomically(tmp_path):
    private=tmp_path/'private';private.mkdir();(private/'manifest.json').write_text('complete')
    target=tmp_path/'output'
    assert install_if_absent(private,target)
    assert not private.exists() and (target/'manifest.json').read_text()=='complete'


@pytest.mark.parametrize('owned_files',[False,True])
def test_original_worker_directory_is_never_replaced(tmp_path,owned_files):
    private=tmp_path/'private';private.mkdir();(private/'manifest.json').write_text('prepared')
    target=tmp_path/'output';target.mkdir();inode=target.stat().st_ino
    if owned_files:(target/'pipeline_status.json').write_text('running')
    assert not install_if_absent(private,target)
    assert target.stat().st_ino==inode and not (target/'manifest.json').exists()
    assert private.exists()
    if owned_files:assert (target/'pipeline_status.json').read_text()=='running'
