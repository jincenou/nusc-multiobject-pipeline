"""Count explicitly registered live external workers, checking command identity."""
import json
from pathlib import Path


def live_reservations(receipts, proc_root=Path('/proc')):
    found = []
    seen = set()
    for source in receipts:
        path = Path(source)
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        pid, gpu = int(row['pid']), int(row['gpu'])
        command = row.get('command', row.get('cmd'))
        if not isinstance(command, list) or not command or any(not isinstance(x, str) for x in command):
            raise ValueError('Reservation requires an exact argv list')
        if pid <= 0 or gpu not in range(8):
            raise ValueError('Invalid reserved PID or physical GPU')
        try:
            current = (Path(proc_root)/str(pid)/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        except FileNotFoundError:
            continue
        if current != [x.encode() for x in command] or pid in seen:
            continue
        seen.add(pid)
        found.append(dict(pid=pid, gpu=gpu, receipt=str(path)))
    return found
