"""Replace byte-identical PNG copies with hard links; retain every path and byte.

Use only on quiescent, immutable output trees. Plan first, then apply the exact
plan. Source datasets, assets and checkpoints need not be included.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import stat
import time
import uuid


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def identity(path):
    s=Path(path).lstat()
    if not stat.S_ISREG(s.st_mode):raise ValueError('Require a regular file: '+str(path))
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,stat.S_IMODE(s.st_mode)]


def plan(roots, minimum_bytes=65536):
    roots=[Path(p).resolve() for p in roots];inodes={};seen=set()
    for root in roots:
        for p in sorted(root.rglob('*.png')):
            if p.is_symlink() or p.resolve()!=p or p in seen:continue
            seen.add(p);key=identity(p)
            if key[2]<minimum_bytes:continue
            item=inodes.setdefault(tuple(key[:2]),dict(identity=key,paths=[],blocks=p.stat().st_blocks,nlink=p.stat().st_nlink))
            item['paths'].append(str(p))
    sizes=defaultdict(list)
    for item in inodes.values():sizes[(item['identity'][0],item['identity'][2],item['identity'][4])].append(item)
    matches=[]
    for items in sizes.values():
        if len(items)<2:continue
        hashes=defaultdict(list)
        for item in items:
            p=item['paths'][0];sha=digest(p)
            if identity(p)!=item['identity']:raise ValueError('File changed while planning')
            hashes[sha].append(item)
        for sha,duplicates in hashes.items():
            if len(duplicates)<2:continue
            duplicates.sort(key=lambda item:(-item['nlink'],item['paths'][0]))
            matches.append(dict(sha256=sha,canonical=duplicates[0],duplicates=duplicates[1:]))
    return dict(created=time.time(),roots=[str(p) for p in roots],minimum_bytes=minimum_bytes,
        scanned_paths=len(seen),scanned_inodes=len(inodes),matches=matches,
        estimated_reclaim_bytes=sum(item['blocks']*512 for group in matches for item in group['duplicates'] if item['nlink']==len(item['paths'])),
        policy='Retain every image path and exact bytes; replace only same-device, same-mode, SHA-256-identical regular files. No image or evidence deletion.')


def apply(report):
    roots=[Path(p).resolve() for p in report['roots']];changed=0;freed=0
    def check_path(p):
        p=Path(p)
        if p.resolve()!=p or not any(p.is_relative_to(root) for root in roots):raise ValueError('Path escaped planned roots')
        return p
    for group in report['matches']:
        canonical=check_path(group['canonical']['paths'][0]);expected=group['canonical']['identity']
        if identity(canonical)!=expected or digest(canonical)!=group['sha256']:raise ValueError('Canonical changed after planning')
        for item in group['duplicates']:
            paths=[check_path(p) for p in item['paths']]
            # Allow replay after a completed or partially applied plan.
            pending=[p for p in paths if identity(p)[:2]!=expected[:2]]
            if not pending:continue
            if any(identity(p)!=item['identity'] for p in pending) or digest(pending[0])!=group['sha256']:
                raise ValueError('Duplicate changed after planning')
            with pending[0].open('rb') as original:
                for p in pending:
                    temporary=p.with_name(p.name+'.dedup-'+uuid.uuid4().hex)
                    try:
                        os.link(canonical,temporary)
                        if identity(p)!=item['identity']:raise ValueError('Destination changed during linking')
                        os.replace(temporary,p)
                        if identity(p)[:2]!=expected[:2]:raise ValueError('Replacement inode mismatch')
                    finally:
                        if temporary.exists():temporary.unlink()
                    changed+=1
                old=os.fstat(original.fileno())
                if old.st_nlink==0:freed+=old.st_blocks*512
    return dict(finished=time.time(),relinked_paths=changed,reclaimed_allocated_bytes=freed,status='passed_exact_content_deduplication')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,action='append',default=[])
    p.add_argument('--apply-plan',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.apply_plan:
        if a.root:raise ValueError('Apply the planned roots without overrides')
        result=apply(json.loads(a.apply_plan.read_text()));result['plan_sha256']=digest(a.apply_plan)
    else:
        if not a.root:raise ValueError('Supply explicit output roots')
        result=plan(a.root)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='matches'},indent=2))


if __name__=='__main__':main()
