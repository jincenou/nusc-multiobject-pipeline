"""Retire only redundant PNG outputs backed by a current published replacement.

Never removes weights, plans, assets, audit JSON, or current dataset paths.
Uses renderer locks; stopped/incomplete batches are not candidates.
"""
import collections
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

ROOT = Path('/mnt/ojc/workplace2/splatad_pair/experiments/full_frame_20261124')
PRODUCTION = Path('/mnt/ojc/workplace2/harm_data_v2/production')
OUT = ROOT/'storage_cleanup_20261128'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    dataset = (PRODUCTION/'current').resolve(strict=True)
    published = {}
    with (dataset/'metadata/groups.jsonl').open() as stream:
        for line in stream:
            group = json.loads(line)
            published[group['audit_sha256']] = dataset/group['audit']
    held = dataset/'metadata/held_groups.json'
    held_digest = sha(held)
    batches = collections.defaultdict(list)
    for row in read(held):
        if row['reason'] != 'redundant_combination_same_capture':
            continue
        audit = Path(row['audit'])
        root = audit.parent.parent.parent
        assert root.is_relative_to(ROOT) and audit.parent.parent.name == 'groups'
        assert not any(p.is_symlink() for p in [audit, audit.parent, audit.parent.parent, root])
        if read(root/'status.json')['state'] not in ['finished_candidates', 'finished_with_failures']:
            continue
        winner = published[row['retained_audit_sha256']]
        assert sha(winner) == row['retained_audit_sha256']
        a, b = read(audit), read(winner)
        assert a['scene'] == b['scene'] == row['scene']
        assert sorted(a['recipe']['exposures']) == sorted(b['recipe']['exposures'])
        assert len(b['instance_tokens']) >= len(a['instance_tokens'])
        assert sha(audit) not in published
        batches[root].append((audit, row))
    before = shutil.disk_usage(ROOT).free
    deleted = freed = retired = 0
    skipped = []
    with gzip.open(OUT/'deleted_paths.jsonl.gz', 'at', compresslevel=1) as log:
        def unlink(p):
            nonlocal deleted, freed
            assert p.suffix == '.png' and not p.is_symlink() and p.is_relative_to(ROOT)
            s = p.stat()
            released = s.st_blocks*512 if s.st_nlink == 1 else 0
            log.write(json.dumps([str(p), s.st_size, released])+'\n')
            p.unlink()
            deleted += 1
            freed += released

        for root, rows in batches.items():
            assert (PRODUCTION/'current').resolve() == dataset
            with (root/'.lock').open('a') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    skipped.append(str(root))
                    continue
                assert read(root/'status.json')['state'] in ['finished_candidates', 'finished_with_failures']
                for audit, row in rows:
                    marker = dict(schema=1, reason=row['reason'], audit_sha256=sha(audit),
                        retained_audit_sha256=row['retained_audit_sha256'],
                        published_dataset=str(dataset), held_groups_sha256=held_digest,
                        updated=time.time())
                    destination = audit.parent/'retired_output.json'
                    temporary = destination.with_suffix('.tmp')
                    temporary.write_text(json.dumps(marker, indent=2)+'\n')
                    temporary.replace(destination)
                    for image in audit.parent.glob('*.png'):
                        unlink(image)
                    retired += 1
                # PNGs referenced by surviving groups/current publication retain links.
                for blob in (root/'blobs').glob('*/*.png'):
                    if not blob.is_symlink() and blob.stat().st_nlink == 1:
                        unlink(blob)
            log.flush()
            print(json.dumps(dict(retired=retired, deleted=deleted, freed_gib=freed/2**30)), flush=True)
    assert (PRODUCTION/'current').resolve() == dataset
    missing = []
    references = 0
    with (dataset/'metadata/exposures.jsonl').open() as stream:
        for line in stream:
            for entry in json.loads(line)['files'].values():
                references += 1
                if not (dataset/entry['path']).is_file():
                    missing.append(entry['path'])
    receipt = dict(state='completed' if not missing else 'verification_failed',
        dataset=str(dataset), retired_groups=retired, deleted_png_paths=deleted,
        freed_allocated_gib=freed/2**30, free_before_gib=before/2**30,
        free_after_gib=shutil.disk_usage(ROOT).free/2**30,
        current_image_references_checked=references, missing_current_files=missing,
        skipped_active_roots=skipped, time=time.time(),
        weights_assets_plans_and_audits_preserved=True)
    (OUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt), flush=True)
    assert not missing


if __name__ == '__main__':
    main()
