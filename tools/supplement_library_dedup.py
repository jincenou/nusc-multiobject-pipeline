"""Resolve exact source identities from the live library, independent of producer labels."""
import hashlib
import json
from pathlib import Path
import re

LIBRARY=Path('/mnt/ojc/workplace1/asset_library')


def instance_tokens(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key=='instance_token' and isinstance(item,str) and re.fullmatch('[0-9a-f]{32}',item):
                yield item
            elif key not in {'quality','defects'}:
                yield from instance_tokens(item)
    elif isinstance(value,list):
        for item in value:yield from instance_tokens(item)


def library_index(library=LIBRARY):
    library=Path(library);manifest=library/'manifests/asset_library_rigid.json'
    payload=manifest.read_bytes();index={}
    for row in json.loads(payload)['assets']:
        if row.get('status') not in {'keep','review'}:continue
        # Producer namespace is not the dataset of the reference image.
        # Read explicit nested source tokens, never infer from arbitrary hashes.
        tokens=set(instance_tokens(row.get('provenance',{})))
        source=library/row['source_path']
        record=dict(asset_id=row.get('global_uid',row['uid']),status=row['status'],
                    path=str(source),payload_present=source.is_file(),
                    action='reuse_existing' if row['status']=='keep' and source.is_file() else 'hold_existing_for_review')
        for token in tokens:index.setdefault(token,[]).append(record)
    return index,dict(path=str(manifest),sha256=hashlib.sha256(payload).hexdigest(),
                      exact_source_instances=len(index),method='Explicit nested instance tokens; producer dataset labels do not exclude records')


def split_routes(rows,index):
    novel=[];existing=[]
    for row in rows:
        token=row['source']['instance_token'];matches=index.get(token,[])
        if matches:existing.append(dict(obj_id=row['obj_id'],instance_token=token,matches=matches))
        else:novel.append(row)
    return novel,existing
