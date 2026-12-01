"""Recognize explicitly revoked, unpublished queues without deleting evidence."""
from pathlib import Path
from tools.source_screening_state import read,sha


def revoked_queue(queue_path):
    queue_path=Path(queue_path);marker=queue_path.parent/'revocation.json'
    if not marker.exists():return None
    record=read(marker)
    if (record.get('state')!='revoked_unpublished_incorrect_member_decisions'
            or record.get('queue_sha256')!=sha(queue_path)):
        raise ValueError('Invalid or changed queue revocation')
    proof=record['unpublished_proof']
    if sha(proof['path'])!=proof['sha256']:raise ValueError('Queue revocation evidence changed')
    observation=read(proof['path'])
    if (observation['queue']['sha256']!=record['queue_sha256']
            or Path(observation['queue']['path']).resolve()!=queue_path.resolve()
            or observation['published_overlap'] or observation['save_receipts']):
        raise ValueError('Only proven unpublished queues may release their capture reservations')
    if observation['captures']!=record['capture_count']:raise ValueError('Revoked capture count changed')
    jobs=read(queue_path)['jobs']
    expected={str(Path(j['spec']).resolve()):j['spec_sha256'] for j in jobs}
    actual={str(Path(r['spec']['path']).resolve()):r['spec']['sha256'] for r in observation['incorrect_contracts']}
    if expected!=actual or len(actual)!=len(jobs):raise ValueError('Revocation does not cover the original queue exactly')
    return record
