"""Select an explicitly verified native snapshot for future, unfrozen work."""
from pathlib import Path

from tools.source_screening_state import read, sha


def effective_native_root(fresh, requested):
    fresh, requested = Path(fresh).resolve(), Path(requested).resolve()
    pointer = fresh/'native_support_current.json'
    if not pointer.exists():
        return requested
    selection = read(pointer)
    target = Path(selection['root']).resolve()
    applicable = {Path(p).resolve() for p in selection['supersedes']} | {target}
    if requested not in applicable:
        return requested
    if target.parent != fresh or selection['state'] != 'verified_future_native_support':
        raise ValueError('Invalid native support selection scope')
    for name in ['summary', 'captures', 'readiness', 'verification']:
        ref = selection[name]
        if sha(ref['path']) != ref['sha256']:
            raise ValueError('Selected native support evidence changed: '+name)
    expected = {'summary': 'summary.json', 'captures': 'captures.json',
                'readiness': 'native_readiness.json'}
    for name, filename in expected.items():
        if Path(selection[name]['path']).resolve() != target/filename:
            raise ValueError('Native support evidence is outside selected snapshot')
    return target
