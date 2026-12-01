"""Plan/apply image retirement for an explicitly excluded, paused scene.

Only audited group PNGs and their scene-local content-addressed PNGs are
unlinked. Audits, previews, models, raw data and external hardlinks survive.
Apply requires the exact saved plan; interrupted applies can resume it.
"""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import re
import stat
import time


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def safe(root, relative):
    path = root / relative
    if path.resolve() != path.absolute() or not path.is_relative_to(root):
        raise ValueError('Unsafe path: ' + str(path))
    return path


@contextmanager
def guards(root, scene):
    if not re.fullmatch(r'scene-\d{4}', scene):
        raise ValueError('Invalid scene')
    folder = safe(root, 'scenes/' + scene)
    with ExitStack() as stack:
        for relative in ['.service.lock', f'scenes/{scene}/.worker.lock',
                         f'scenes/{scene}/rendered/.lock']:
            lease = stack.enter_context(safe(root, relative).open('a'))
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (root / 'STOP_AFTER_CURRENT').is_file() or not (root / 'control/user_pause.json').is_file():
            raise ValueError('Production must remain explicitly paused')
        exclusion = json.loads((folder / 'exclusion.json').read_text())
        if exclusion.get('scene') != scene or exclusion.get('status') != 'excluded_by_user' or exclusion.get('existing_pairs_eligible') is not False:
            raise ValueError('Scene lacks explicit exclusion')
        # Refuse to invalidate any full-audit snapshot, even if its reader has
        # finished: retirement of audited candidates needs a separate workflow.
        for snapshot in (root / 'reviews').glob('*/snapshot.json'):
            data = json.loads(snapshot.read_text())
            if any(task.get('scene') == scene for task in data.get('tasks', [])):
                raise ValueError('Scene belongs to an audit snapshot: ' + str(snapshot))
        yield folder


def inventory(root, scene):
    folder = root / 'scenes' / scene / 'rendered'
    groups, files, digests, cache = [], {}, set(), {}

    def record(path, expected):
        path = safe(root, str(path.relative_to(root)))
        s = path.lstat()
        if not stat.S_ISREG(s.st_mode):
            raise ValueError('Not a regular file: ' + str(path))
        key = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
        if key not in cache:
            cache[key] = sha(path)
        if cache[key] != expected:
            raise ValueError('Image hash mismatch: ' + str(path))
        files[str(path.relative_to(root))] = dict(sha256=expected, device=s.st_dev,
            inode=s.st_ino, size=s.st_size, mtime_ns=s.st_mtime_ns,
            links=s.st_nlink, blocks=s.st_blocks)

    for group in sorted((folder / 'groups').iterdir()):
        safe(root, str(group.relative_to(root)))
        audit = group / 'audit.json'
        safe(root, str(audit.relative_to(root)))
        data = json.loads(audit.read_text())
        if data['scene'] != scene or len(data['views']) != 6:
            raise ValueError('Unexpected group: ' + str(group))
        expected = {audit}
        for view in data['views']:
            for image in view['files'].values():
                name = image['path']
                if Path(name).name != name or not name.endswith('.png'):
                    raise ValueError('Nonlocal image reference')
                path = group / name
                record(path, image['sha256'])
                digests.add(image['sha256'])
                expected.add(path)
        if set(group.iterdir()) != expected:
            raise ValueError('Unexpected group files: ' + str(group))
        groups.append(dict(audit=str(audit.relative_to(root)), audit_sha256=sha(audit)))
    if not groups:
        raise ValueError('No candidate groups')
    # Only blobs named in these audits are eligible. Unrelated cached blobs
    # are deliberately retained. Hardlinks outside this scene are untouched.
    for digest in sorted(digests):
        path = folder / 'blobs' / digest[:2] / (digest + '.png')
        if path.exists():
            record(path, digest)
    links = Counter((f['device'], f['inode']) for f in files.values())
    unique = {(f['device'], f['inode']): f for f in files.values()}
    reclaim = sum(f['blocks'] * 512 for key, f in unique.items() if links[key] == f['links'])
    return dict(root=str(root), scene=scene, groups=groups, files=files,
                estimated_reclaim_bytes=reclaim, reason='explicit_user_scene_exclusion')


def apply(root, plan_path, plan):
    receipt_path = plan_path.with_name(plan_path.stem + '.receipt.json')
    fingerprint = sha(plan_path)
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    if receipt and receipt['plan_sha256'] != fingerprint:
        raise ValueError('Receipt belongs to a different plan')
    if receipt and receipt['state'] == 'completed':
        return receipt
    resuming = receipt is not None
    if not resuming and inventory(root, plan['scene']) != plan:
        raise ValueError('Inventory changed; regenerate and review plan')
    # Preflight every remaining image and audit before unlinking anything.
    for row in plan['groups']:
        audit = safe(root, row['audit'])
        archived = audit.with_name('audit.retired.json')
        if sha(audit if audit.exists() else archived) != row['audit_sha256']:
            raise ValueError('Audit changed')
    for relative, entry in plan['files'].items():
        path = safe(root, relative)
        if not path.exists() and resuming:
            continue
        s = path.lstat()
        if (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) != (entry['device'], entry['inode'], entry['size'], entry['mtime_ns']):
            raise ValueError('Image changed: ' + str(path))
    if not receipt:
        receipt = dict(state='applying', started=time.time(), plan_sha256=fingerprint,
                       scene=plan['scene'], groups=len(plan['groups']), files=len(plan['files']),
                       estimated_reclaim_bytes=plan['estimated_reclaim_bytes'])
        save(receipt_path, receipt)
    for relative in plan['files']:
        path = safe(root, relative)
        if path.exists():
            path.unlink()
    for row in plan['groups']:
        audit = safe(root, row['audit'])
        archived = audit.with_name('audit.retired.json')
        if audit.exists():
            audit.rename(archived)
        save(audit.with_name('retirement.json'), dict(state='retired',
             audit_sha256=row['audit_sha256'], reason=plan['reason'], plan=str(plan_path),
             plan_sha256=fingerprint, original_images_deleted=True))
    receipt.update(state='completed', finished=time.time(),
                   remaining_planned_images=sum((root / p).exists() for p in plan['files']))
    save(receipt_path, receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--scene', required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--write-plan', type=Path)
    action.add_argument('--apply-plan', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    with guards(root, args.scene):
        if args.write_plan:
            if args.write_plan.exists():
                raise ValueError('Refusing to overwrite plan')
            plan = inventory(root, args.scene)
            save(args.write_plan, plan)
            print(json.dumps(dict(groups=len(plan['groups']), files=len(plan['files']),
                                  estimated_reclaim_bytes=plan['estimated_reclaim_bytes'])))
        else:
            plan = json.loads(args.apply_plan.read_text())
            if plan['root'] != str(root) or plan['scene'] != args.scene:
                raise ValueError('Plan scope mismatch')
            print(json.dumps(apply(root, args.apply_plan, plan)))
