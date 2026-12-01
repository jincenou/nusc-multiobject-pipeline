"""Select completed numbered snapshots across decimal digit boundaries."""
import re


def latest_numbered_file(root, prefix, filename):
    candidates=[]
    for path in root.glob(prefix+'*/'+filename):
        match=re.fullmatch(re.escape(prefix)+r'(\d+)',path.parent.name)
        if match and path.is_file():candidates.append((int(match[1]),path))
    if not candidates:raise FileNotFoundError(f'No completed {prefix} snapshot under {root}')
    return max(candidates,key=lambda item:item[0])[1]
