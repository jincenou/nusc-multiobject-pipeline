"""Move the closed final release without copying images or shared inputs."""
import json
from pathlib import Path
import time

from final_storage_cleanup import ROOT, OUT, read_rows, sha, signature, write

DESTINATION = Path('/mnt/ojc/workplace1/asset_library/dataset_splatad')


def main():
    plan = json.loads((OUT/'plan.json').read_text())
    cleanup = json.loads((OUT/'cleanup_receipt.json').read_text())
    assert cleanup['state'] == 'completed'
    assert sha(OUT/'final_files.jsonl.gz') == plan['final_snapshot_sha256']
    source = Path(plan['final'])
    assert source.is_dir() and not source.is_symlink()
    assert (ROOT/'dataset/current').resolve() == source
    assert not DESTINATION.exists() and not DESTINATION.is_symlink(), 'Never overwrite an existing dataset'
    assert source.stat().st_dev == DESTINATION.parent.stat().st_dev, 'Use an independently verified copy for cross-filesystem migration'
    assert list(source.parent.iterdir()) == [source], 'Old versions must already be retired'
    temporary = ROOT/'dataset/.current_migration'
    assert not temporary.exists() and not temporary.is_symlink()
    prefix = source.relative_to(ROOT)
    write('migration_status.json', dict(state='moving', source=str(source), destination=str(DESTINATION), started=time.time()))
    # Atomic same-filesystem directory rename: file contents and hardlink
    # identities stay unchanged, and no second physical dataset is created.
    source.rename(DESTINATION)
    temporary.symlink_to(DESTINATION, target_is_directory=True)
    temporary.replace(ROOT/'dataset/current')
    verified = 0
    for row in read_rows(OUT/'final_files.jsonl.gz'):
        path = DESTINATION/Path(row['path']).relative_to(prefix)
        assert signature(path) == row['signature'], str(path)
        if 'sha256' in row:
            assert sha(path) == row['sha256'], str(path)
        verified += 1
    assert verified == plan['final_snapshot']['files']
    source.parent.rmdir()
    # README is not a member of the immutable metadata/image checksum index.
    readme = DESTINATION/'README.txt'
    before = sha(readme)
    text = readme.read_text().replace('Previous versions are retained.', 'Obsolete versions and generation intermediates have been retired.')
    text += '\nFinal dataset location: '+str(DESTINATION)+'\nCode, README and archived experiment records: '+str(ROOT)+'\n'
    tmp = readme.with_suffix('.tmp')
    tmp.write_text(text)
    tmp.replace(readme)
    result = dict(state='completed', source=str(source), destination=str(DESTINATION),
                  method='same-filesystem directory rename; no image copies',
                  files_verified_before_readme_update=verified,
                  training_image_files=plan['final_snapshot']['images'],
                  compatibility_symlink=str(ROOT/'dataset/current'),
                  readme_before_sha256=before, readme_after_sha256=sha(readme),
                  completed=time.time())
    write('migration_receipt.json', result)
    write('migration_status.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
