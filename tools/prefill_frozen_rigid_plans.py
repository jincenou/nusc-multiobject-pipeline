"""Prepare frozen jobs on CPU and atomically install only untouched output dirs."""
import argparse
import ctypes
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools'),str(ROOT/'experiments/full_frame_20261124/source')]
from tools.source_screening_state import read,write,sha
from tools.prepare_reviewed_rigid_clip import prepare


def install_if_absent(source,destination):
    """A concurrent original worker wins even if its new directory is empty."""
    source,destination=Path(source),Path(destination)
    libc=ctypes.CDLL(None,use_errno=True)
    rename=libc.renameat2
    rename.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    rename.restype=ctypes.c_int
    result=rename(-100,os.fsencode(source),-100,os.fsencode(destination),1)
    if result==0:return True
    error=ctypes.get_errno()
    if error in (errno.EEXIST,errno.ENOTEMPTY):return False
    raise OSError(error,os.strerror(error))


def ref(p):return dict(path=str(p),sha256=sha(p))


def staged_manifest(shadow,destination):
    manifest=read(shadow/'manifest.json')
    for bundle in manifest['bundles']:
        for member in bundle['members']:
            for key in ['plan','motion']:
                member[key]=str(destination/Path(member[key]).relative_to(shadow))
    return manifest


def build_install(shadow,install,destination,spec_sha):
    manifest=staged_manifest(shadow,destination)
    assert manifest['asset_input_spec']['sha256']==spec_sha
    install.mkdir()
    shutil.copytree(shadow/'plans',install/'plans',copy_function=os.link)
    write(install/'manifest.json',manifest)
    queue=read(shadow/'queue.json')
    for job in queue['jobs']:job['manifest']=str(destination/'manifest.json')
    write(install/'queue.json',queue)
    write(install/'cpu_prefill_receipt.json',dict(created=time.time(),source_shadow=str(shadow),
        original_frozen_spec=manifest['asset_input_spec'],manifest_sha256=sha(install/'manifest.json'),
        cuda_initialized=False,new_asset_payloads=False,original_output=str(destination)))


def run(fresh,output,parity_only=False):
    assert not (output/'status.json').exists(),'Do not duplicate an existing prefill execution'
    output.mkdir(parents=True,exist_ok=True)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU prefill must hide every CUDA device'
    import torch
    assert not torch.cuda.is_initialized()
    sources=[]
    for n in [98,100,101]:
        q=fresh/f'joint{n}/queue.json'
        for index,job in enumerate(read(q)['jobs']):
            destination=Path(job['output']);spec=read(job['spec'])
            if parity_only:
                if not (destination/'save_receipt.json').exists():continue
            elif destination.exists():continue
            sources.append(dict(queue=ref(q),index=index,job=job,captures=spec['captures']))
    assert len({r['job']['output'] for r in sources})==len(sources)
    # Work at the far end first; native capture tables are shared per scene.
    sources.sort(key=lambda r:(r['captures'],r['index']),reverse=True)
    if parity_only:sources=sources[:1]
    write(output/'inputs.json',dict(created=time.time(),frozen_jobs=sources,cpu_only=True))
    write(output/'status.json',dict(state='cpu_prefill_running',pid=os.getpid(),updated=time.time(),
        processed=0,total=len(sources),prepared=0,failed=0,cuda_initialized=False))
    started=time.time();shared={};last_captures=None;results=[]
    for i,row in enumerate(sources):
        job=row['job'];destination=Path(job['output']);identifier=hashlib.sha256(job['spec'].encode()).hexdigest()[:20]
        if not parity_only and destination.exists():
            results.append(dict(output=str(destination),state='original_worker_already_owns_output'));continue
        if row['captures']!=last_captures:
            shared.clear();last_captures=row['captures']
        shadow=output/'prepared'/identifier;install=output/'install'/identifier
        tick=time.time()
        try:
            assert sha(job['spec'])==job['spec_sha256']
            prepare(Path(job['spec']),shadow,shared_cpu=shared)
            assert not torch.cuda.is_initialized()
            if parity_only:
                assert staged_manifest(shadow,destination)==read(destination/'manifest.json')
                compared=[]
                for path in (shadow/'plans').rglob('*'):
                    if path.is_file():
                        other=destination/path.relative_to(shadow)
                        assert sha(path)==sha(other),str(other)
                        compared.append(ref(other))
                result=dict(output=str(destination),state='real_completed_job_parity_passed',
                    compared_plan_motion_files=compared,manifest_unchanged=ref(destination/'manifest.json'))
            else:
                install.parent.mkdir(parents=True,exist_ok=True)
                build_install(shadow,install,destination,job['spec_sha256'])
                installed=install_if_absent(install,destination)
                result=dict(output=str(destination),state='atomically_prepared' if installed else 'original_worker_won_race',
                    spec=ref(job['spec']),shadow=str(shadow),manifest=ref(destination/'manifest.json') if installed else None)
            result['seconds']=time.time()-tick;results.append(result)
        except (Exception,SystemExit) as error:
            results.append(dict(output=str(destination),state='prefill_failed_original_job_untouched',
                error_type=type(error).__name__,reason=str(error),seconds=time.time()-tick))
            if parity_only:raise
        write(output/'status.json',dict(state='cpu_prefill_running',pid=os.getpid(),updated=time.time(),
            processed=i+1,total=len(sources),prepared=sum(r['state']=='atomically_prepared' for r in results),
            failed=sum(r['state']=='prefill_failed_original_job_untouched' for r in results),cuda_initialized=torch.cuda.is_initialized()))
    write(output/'results.json',dict(created=time.time(),results=results))
    write(output/'status.json',dict(state='parity_verified' if parity_only else 'cpu_prefill_finished',pid=os.getpid(),
        updated=time.time(),total=len(sources),prepared=sum(r['state']=='atomically_prepared' for r in results),
        failed=sum(r['state']=='prefill_failed_original_job_untouched' for r in results),
        skipped=sum(r['state'].startswith('original_worker') for r in results),seconds=time.time()-started,
        cuda_initialized=torch.cuda.is_initialized(),new_assets_generated=0,original_contracts_changed=False))
    print(json.dumps(read(output/'status.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fresh',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--parity-only',action='store_true');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'.execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.fresh.resolve(),a.output.resolve(),a.parity_only)
