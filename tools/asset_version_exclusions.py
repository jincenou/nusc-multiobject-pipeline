"""Explicit user exclusions bind to a payload version, not the entire scene."""
import hashlib
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=128)
def _sha(path, mtime_ns, size):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def excluded_version(scene, asset_id, instance_token, asset_path, rules):
    matches=[r for r in rules if r['scene']==scene and
             (r['asset_id']==asset_id or r['instance_token']==instance_token)]
    if not matches:
        return None
    path=Path(asset_path);st=path.stat()
    digest=_sha(str(path.resolve()),st.st_mtime_ns,st.st_size)
    return next((r for r in matches if r['asset_sha256']==digest),None)
