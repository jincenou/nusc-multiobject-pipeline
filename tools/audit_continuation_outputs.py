"""Audit finished continuation renders on CPU, without certifying visual quality."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    config = read(args.config)
    root = Path(config['run_root'])
    output = root/'integrity_audits'
    output.mkdir(exist_ok=True)
    lease = (output/'.lock').open('a')
    # A terminated supervisor may need a moment to release its lease.
    for attempt in range(30):
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if attempt == 29:
                raise
            time.sleep(1)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from audit_subset_locality import audit
    while True:
        states = {}
        jobs = []
        for folder in sorted((root/'continuation').glob('scene-*')):
            jobs.append((folder.name, folder.name, folder/'full', root/'scenes'/folder.name/'manifest.json', None))
        for request in sorted((root/'continuation/production_delta_requests').glob('*.json')):
            req = read(request)
            manifest = Path(req['manifest'])
            if not manifest.exists():
                continue
            metadata = Path(read(manifest)['captures']).with_suffix('').with_suffix('.json')
            scene = read(metadata)['scene']
            job_id = 'delta_' + request.stem
            jobs.append((scene, job_id, root/'continuation'/job_id/'delta', manifest, req['manifest_sha256']))
        for scene, job_id, render, manifest, expected_manifest in jobs:
            if scene in config.get('excluded_scenes', []) or scene == 'scene-0012':
                continue
            status = render/'status.json'
            if not status.exists() or read(status).get('state') not in ('finished_candidates', 'finished_with_failures'):
                continue
            paths = sorted((render/'groups').glob('*/audit.json'))
            snapshot = dict(manifest=str(manifest), manifest_sha256=sha(manifest),
                            audits=[(str(p), sha(p)) for p in paths],
                            auditor_sha256=sha(Path(__file__).with_name('audit_subset_locality.py')))
            key = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
            dest = output/scene/key
            receipt = dest/'receipt.json'
            if receipt.exists():
                states[job_id] = read(receipt)
                continue
            write(dest/'snapshot.json', snapshot)
            write(output/'status.json', dict(pid=os.getpid(), updated=time.time(), active_scene=scene, states=states))
            try:
                if expected_manifest is not None and sha(manifest) != expected_manifest:
                    raise ValueError('Queued delta manifest changed')
                if not paths:
                    raise ValueError('No completed groups to audit')
                result = audit(manifest, paths, Path(config['source']), dest/'report.json', final_input_only=True)
                if sha(manifest) != snapshot['manifest_sha256'] or any(sha(Path(p)) != h for p, h in snapshot['audits']):
                    raise ValueError('Frozen inputs changed during audit')
                counts = {}
                for row in result['results']:
                    counts[row['status']] = counts.get(row['status'], 0) + 1
                value = dict(state='checked', groups=len(paths), counts=counts,
                             report=str(dest/'report.json'), report_sha256=sha(dest/'report.json'),
                             training_quality_certified=False)
            except Exception as error:
                value = dict(state='audit_failed', error=type(error).__name__+': '+str(error))
            write(receipt, value)
            states[job_id] = value
        write(output/'status.json', dict(pid=os.getpid(), updated=time.time(), active_scene=None, states=states))
        if args.once:
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
