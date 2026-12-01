"""Run-specific, receipt-backed archival and cleanup of a closed local batch.

No symlink is followed and the current published release is never a candidate.
Archive verification and final-file signatures are required before unlinking.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tarfile
import time

ROOT = Path('/mnt/ojc/workplace2/splatad_pair')
OUT = ROOT/'experiments/final_cleanup_20261103'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, data):
    p = OUT/name
    tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(p)


def signature(path):
    s = path.lstat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, stat.S_IFMT(s.st_mode)]


def read_rows(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


def record(path):
    s = path.lstat()
    return dict(path=str(path.relative_to(ROOT)), signature=signature(path),
                blocks=s.st_blocks*512, nlink=s.st_nlink,
                link=os.readlink(path) if path.is_symlink() else None)


def keep_record(path):
    if path.is_symlink():
        return False  # The manifest records the target; never copy its data.
    ext = path.suffix.lower()
    if ext in {'.ckpt', '.pth', '.pt', '.npz', '.npy', '.ply', '.mp4',
               '.o', '.so', '.pyc', '.pyo', '.linktmp', '.lock'}:
        return False
    if '__pycache__' in path.parts or '.pytest_cache' in path.parts:
        return False
    if ext == '.png':
        return bool({'reviews', 'review', 'quality', 'smoke_quality', 'reports',
                     'pilots', 'metadata'} & set(path.parts))
    # Includes configurations, plans, audits, logs, event files, code snapshots,
    # review figures and old-version manifests. Unknown extensions are retained.
    return True


def final_snapshot(final):
    counts = Counter()
    with gzip.open(OUT/'final_files.jsonl.gz', 'wt') as log:
        for base, dirs, files in os.walk(final, followlinks=False):
            for name in dirs:
                assert not (Path(base)/name).is_symlink(), 'Final directory has a symlink'
            for name in files:
                path = Path(base)/name
                assert path.is_file() and not path.is_symlink(), str(path)
                row = record(path)
                if path.suffix != '.png':
                    row['sha256'] = sha(path)
                counts[path.suffix] += 1
                log.write(json.dumps(row)+'\n')
    checks = json.loads((final/'checksums.json').read_text())
    for rel, expected in checks['metadata'].items():
        assert sha(final/rel) == expected, rel
    images = set()
    with (final/'metadata/exposures.jsonl').open() as f:
        for line in f:
            exposure = json.loads(line)
            assert set(exposure['files']) == {'input', 'target', 'gt', 'mask'}
            for item in exposure['files'].values():
                rel = Path(item['path'])
                assert not rel.is_absolute() and '..' not in rel.parts
                assert (final/rel).is_file(), str(rel)
                images.add(str(rel))
    assert counts['.png'] >= len(images) == 434300
    return dict(files=sum(counts.values()), by_extension=dict(counts), images=len(images))


def verify_final():
    plan = json.loads((OUT/'plan.json').read_text())
    assert (ROOT/'dataset/current').resolve() == Path(plan['final'])
    count = 0
    for row in read_rows(OUT/'final_files.jsonl.gz'):
        path = ROOT/row['path']
        assert signature(path) == row['signature'], 'Final file changed: '+str(path)
        if 'sha256' in row:
            assert sha(path) == row['sha256'], str(path)
        count += 1
    assert count == plan['final_snapshot']['files']
    return count


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT/'plan.json').exists(), 'Plan already exists'
    final = (ROOT/'dataset/current').resolve(strict=True)
    assert final.parent == ROOT/'dataset/versions'
    write('status.json', dict(state='snapshotting_final', updated=time.time()))
    snapshot = final_snapshot(final)
    roots = [ROOT/x for x in ['runs', 'pilots', 'reports', 'cache/grid4d_hash',
             'cache/torch_extensions', 'cache/reconstruction_source_v1',
             '__pycache__', 'tools/__pycache__', 'tests/__pycache__', '.pytest_cache']]
    old = [p for p in (ROOT/'dataset/versions').iterdir() if p != final]
    roots += old
    roots = [p for p in roots if p.exists()]
    counts = Counter(); sizes = Counter(); inodes = {}; total = 0
    with gzip.open(OUT/'candidates.jsonl.gz', 'wt') as log:
        for root in roots:
            assert root != final and not root.is_symlink()
            for base, dirs, files in os.walk(root, followlinks=False):
                for name in list(dirs):
                    path = Path(base)/name
                    if path.is_symlink():
                        files.append(name); dirs.remove(name)
                for name in sorted(files):
                    path = Path(base)/name
                    row = record(path)
                    row['archive'] = keep_record(path)
                    assert stat.S_ISREG(row['signature'][4]) or stat.S_ISLNK(row['signature'][4]), str(path)
                    log.write(json.dumps(row)+'\n')
                    category = 'archive_record' if row['archive'] else 'retire_artifact'
                    counts[category] += 1; sizes[category] += row['signature'][2]
                    k = tuple(row['signature'][:2])
                    inode = inodes.setdefault(k, [0, row['nlink'], row['blocks']])
                    inode[0] += 1
                    total += 1
                    if total % 100000 == 0:
                        print('planned', total, flush=True)
    value = dict(created=time.time(), final=str(final), final_snapshot=snapshot,
                 roots=[str(p.relative_to(ROOT)) for p in roots], old_versions=len(old),
                 counts=dict(counts), logical_bytes=dict(sizes),
                 estimated_reclaimable_allocated_bytes=sum(x[2] for x in inodes.values() if x[0] == x[1]),
                 candidates_sha256=sha(OUT/'candidates.jsonl.gz'),
                 final_snapshot_sha256=sha(OUT/'final_files.jsonl.gz'),
                 scope='Closed project only; shared raw nuScenes and asset library excluded. Preserve final release, root source/tests/config/git and archived experiment evidence.')
    write('plan.json', value)
    write('status.json', dict(state='planned', updated=time.time()))
    print(json.dumps(value), flush=True)


def archive():
    p = json.loads((OUT/'plan.json').read_text())
    assert sha(OUT/'candidates.jsonl.gz') == p['candidates_sha256']
    dest = OUT/'experiment_records.tar.gz'
    assert not dest.exists()
    counts = 0
    content_members = {}
    with tarfile.open(dest, 'w:gz', compresslevel=1, dereference=True) as tar, gzip.open(OUT/'archived_files.jsonl.gz', 'wt') as log:
        for row in read_rows(OUT/'candidates.jsonl.gz'):
            if not row['archive']:
                continue
            path = ROOT/row['path']
            assert signature(path) == row['signature'], str(path)
            expected = sha(path)
            info = tar.gettarinfo(path, arcname=row['path'])
            content_key = (info.size, expected)
            if content_key in content_members:
                info.type = tarfile.LNKTYPE
                info.linkname = content_members[content_key]
                info.size = 0
                tar.addfile(info)
            else:
                with path.open('rb') as stream:
                    tar.addfile(info, stream)
                content_members[content_key] = row['path']
            assert signature(path) == row['signature'], str(path)
            log.write(json.dumps(dict(path=row['path'], sha256=expected, size=row['signature'][2]))+'\n')
            counts += 1
            if counts % 5000 == 0:
                write('status.json', dict(state='archiving', archived=counts, updated=time.time()))
                print('archived', counts, flush=True)
    # Verify every stored member's content independently before authorizing any
    # deletion. No link members or unsafe extraction names are allowed.
    records = iter(read_rows(OUT/'archived_files.jsonl.gz'))
    checked = 0
    verified_members = {}
    with tarfile.open(dest, 'r|gz') as tar:
        for member in tar:
            expected = next(records)
            assert member.name == expected['path']
            assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
            if member.islnk():
                assert verified_members.get(member.linkname) == (expected['size'], expected['sha256']), member.name
            else:
                assert member.isfile(), member.name
                h = hashlib.sha256()
                stream = tar.extractfile(member)
                for block in iter(lambda: stream.read(4*1024*1024), b''):
                    h.update(block)
                assert member.size == expected['size'] and h.hexdigest() == expected['sha256'], member.name
            verified_members[member.name] = (expected['size'], expected['sha256'])
            checked += 1
    assert next(records, None) is None and checked == counts == p['counts']['archive_record']
    final_count = verify_final()
    write('archive_receipt.json', dict(state='verified', members=checked, bytes=dest.stat().st_size,
          sha256=sha(dest), final_files_verified=final_count, completed=time.time()))
    write('status.json', dict(state='archive_verified_ready_for_cleanup', updated=time.time()))
    print('Archive verified:', checked, 'records;', final_count, 'final files unchanged', flush=True)


def apply():
    p = json.loads((OUT/'plan.json').read_text())
    receipt = json.loads((OUT/'archive_receipt.json').read_text())
    assert receipt['state'] == 'verified'
    assert sha(OUT/'experiment_records.tar.gz') == receipt['sha256']
    assert sha(OUT/'candidates.jsonl.gz') == p['candidates_sha256']
    assert sha(OUT/'final_files.jsonl.gz') == p['final_snapshot_sha256']
    verify_final()
    # Global signature check occurs before the first unlink; unexpected writers
    # abort rather than deleting their outputs. Symlink parents are disallowed.
    for row in read_rows(OUT/'candidates.jsonl.gz'):
        path = ROOT/row['path']
        assert signature(path) == row['signature'], str(path)
        assert all(not parent.is_symlink() for parent in path.parents if parent != ROOT), str(path)
    assert not (OUT/'deleted.jsonl.gz').exists()
    freed = count = 0; before = shutil.disk_usage(ROOT).free
    with gzip.open(OUT/'deleted.jsonl.gz', 'wt') as log:
        for row in read_rows(OUT/'candidates.jsonl.gz'):
            path = ROOT/row['path']
            assert signature(path) == row['signature'], str(path)
            s = path.lstat()
            released = s.st_blocks*512 if s.st_nlink == 1 else 0
            path.unlink()
            count += 1; freed += released
            log.write(json.dumps(dict(path=row['path'], last_link_allocated_bytes=released, archived=row['archive']))+'\n')
            if count % 25000 == 0:
                log.flush()
                write('status.json', dict(state='cleaning', deleted=count, allocated_bytes_freed=freed, updated=time.time()))
                print('deleted', count, 'GiB freed', round(freed/2**30, 2), flush=True)
    for rel in p['roots']:
        root = ROOT/rel
        for base, dirs, files in os.walk(root, topdown=False, followlinks=False):
            assert not files, base
            Path(base).rmdir()
    verified = verify_final()
    assert list((ROOT/'dataset/versions').iterdir()) == [Path(p['final'])]
    write('cleanup_receipt.json', dict(state='completed', deleted_paths=count,
          last_link_allocated_bytes=freed, free_before=before, free_after=shutil.disk_usage(ROOT).free,
          final_files_verified=verified, archive_members=receipt['members'],
          archive_bytes=receipt['bytes'], completed=time.time()))
    write('status.json', dict(state='completed', updated=time.time()))
    print((OUT/'cleanup_receipt.json').read_text(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'archive', 'apply'])
    args = parser.parse_args()
    dict(plan=plan, archive=archive, apply=apply)[args.action]()
