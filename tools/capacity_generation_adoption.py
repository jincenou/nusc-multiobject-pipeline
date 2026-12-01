"""Adopt an existing generation guard without submitting generation again."""
from pathlib import Path
import time

from tools.source_screening_state import read, sha
from tools.fresh_generation_results import previews_allowed


def process_matches(identity):
    try:
        proc = Path('/proc', str(identity['pid']))
        fields = (proc/'stat').read_text().rsplit(')', 1)[1].split()
        command = (proc/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        return (fields[0] != 'Z' and fields[19] == identity['start_ticks']
                and command == identity['command'])
    except (FileNotFoundError, ProcessLookupError):
        return False


def validate_adoption(entry, batch, gpus):
    reference = entry['adopt_guard']
    assert sha(reference['path']) == reference['sha256'], 'Changed adoption proof'
    proof = read(reference['path'])
    assert proof['state'] == 'prepared_parent_only_handoff'
    assert proof['batch'] == str(batch) and proof['gpus'] == gpus
    for name in ['source_queue', 'batch_launch']:
        ref = proof[name]
        assert sha(ref['path']) == ref['sha256'], 'Changed original generation evidence'
    original = read(proof['source_queue']['path'])
    rows = [r for r in original['batches'] if r['batch'] == str(batch)]
    assert len(rows) == 1 and rows[0]['routes_sha256'] == entry['routes_sha256']
    launch = read(batch/'launch.json')
    assert all(launch[k] == proof['guard'][k] for k in ['pid', 'start_ticks', 'command'])
    assert proof['generation_not_repeated'] is True
    return proof


def terminal_guard_code(batch, proof):
    status = read(batch/'guard_status.json')
    assert status['pid'] == proof['guard']['pid'] and status['gpus'] == proof['gpus']
    if status['stage'] != 'completed_pending_direct_geometry_review':
        return 75 if status['stage'].startswith('disk_reserve_stop') else 1
    assert previews_allowed(read(batch/'batch_status.json')['stage'], True)
    assert read(batch/'asset_review_status.json')['returncode'] == 0
    return 0


def wait_for_adopted_guard(batch, proof, state):
    # The replacement owns the same GPU leases before entering this function.
    assert not process_matches(proof['original_parent']), 'Original dispatcher still live'
    while process_matches(proof['guard']):
        state('generation_and_previews', batch=str(batch),
              child_pid=proof['guard']['pid'], child_start_ticks=proof['guard']['start_ticks'],
              gpus=proof['gpus'], adopted_existing_guard=True)
        time.sleep(3)
    # Missing processes, stale status, or failures never trigger a new model run.
    return terminal_guard_code(batch, proof)
