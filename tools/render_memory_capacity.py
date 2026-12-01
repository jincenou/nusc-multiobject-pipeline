"""Wait before unattempted frozen renders when shared GPU memory is exhausted."""
import shutil
import time
from pathlib import Path
from tools.batch_worker import write_json


def frozen_memory_thresholds(spec):
    frozen=(spec.get('temporal_contract',{}).get('temporal_contract_version')==2
            or spec.get('independent_capture_contracts') is True)
    return (6144,4096) if frozen else (0,0)


def wait_for_memory(output,phase,minimum_mib,minimum_disk_gib,memory_free,release_cache,
                    sleep=time.sleep,disk_free=None,now=time.time):
    """Do not begin or retry a render here; only admit the next unattempted unit."""
    if minimum_mib<=0:return
    output=Path(output);disk_free=disk_free or (lambda:shutil.disk_usage(output).free/2**30)
    started=now();waits=0
    while True:
        if disk_free()<minimum_disk_gib:
            raise RuntimeError('Disk reserve reached; safe to resume after capacity is available')
        free=memory_free()/2**20
        if free<minimum_mib:
            # Cached tensors can be released without touching active model data.
            release_cache();free=memory_free()/2**20
        if free>=minimum_mib:
            if waits:
                write_json(output/'capacity_wait.json',dict(state='capacity_restored_before_unattempted_render',
                    phase=phase,minimum_free_gpu_mib=minimum_mib,free_gpu_mib=free,waits=waits,
                    started=started,updated=now(),wait_seconds=now()-started,render_retry=False))
            return
        waits+=1
        write_json(output/'capacity_wait.json',dict(state='waiting_gpu_memory_before_unattempted_render',
            phase=phase,minimum_free_gpu_mib=minimum_mib,free_gpu_mib=free,waits=waits,
            started=started,updated=now(),render_retry=False))
        sleep(5)
