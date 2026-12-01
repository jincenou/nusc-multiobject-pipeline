"""Connect reviewed same-instance human reuse to the existing v9 GPU worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,reserve


def prepare(human_root,gpus):
    human_root=Path(human_root).resolve();out=human_root/'diagnostics01';reserve(out)
    binding_index=human_root/'bindings01/index.json';index=read(binding_index)
    config=read(ROOT/'config/local.reuse_pairs_v1.json')
    source=ROOT/'experiments/full_frame_20261124/source'
    env=dict(os.environ,PYTHONPATH=str(source)+':'+str(ROOT)+':'+str(ROOT/'tools'),
             OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env['PATH']
    def one(row):
        dest=out/row['asset_id'];dest.mkdir(parents=True,exist_ok=True);reserve(out)
        assert row['status']=='original_action_binding_and_native_actor_ready_for_diagnostic'
        assert sha(row['binding']['path'])==row['binding']['sha256']
        assert sha(row['capture_cache']['path'])==row['capture_cache']['sha256']
        summary_path=dest/'summary.json';reuse=False
        if summary_path.is_file():
            summary=read(summary_path);plan=read(summary['pilot_plan'])
            motion_path=Path(summary['pilot_motion'])/'manifest.json'
            if motion_path.is_file():
                motion=read(motion_path)
                reuse=(summary['captures']==row['capture_cache']['path']
                       and plan.get('runtime_hasim')==config['hasim']
                       and plan['baked_human_binding']==row['binding']
                       and motion['plan_sha256']==sha(summary['pilot_plan'])
                       and all(Path(m['path']).is_file() and sha(m['path'])==m['sha256'] for m in motion['rows']))
        command=[sys.executable,str(ROOT/'tools/plan_baked_human.py'),
            '--binding',row['binding']['path'],'--captures',row['capture_cache']['path'],
            '--output',str(dest),'--hasim',config['hasim']]
        if not reuse:
            with (dest/'prepare.log').open('w') as log:
                code=subprocess.call(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            if code:
                return dict(scene=row['scene'],asset_id=row['asset_id'],state='preparation_failed_no_individual_retry',returncode=code)
        summary=read(summary_path);plan=read(summary['pilot_plan'])
        valid_keys={c['capture_group_key'] for c in row['supported_real_six_camera_candidates']}
        if plan['capture_group_key'] not in valid_keys:
            return dict(scene=row['scene'],asset_id=row['asset_id'],state='pilot_outside_verified_source_window_defer')
        prepared=ROOT/'experiments/full_frame_20261124/scenes'/row['scene']/'prepared.json'
        if not prepared.is_file():
            prepared=ROOT/'experiments/full_frame_20261124/extensions/complex_environment30_20261125/scenes'/row['scene']/'prepared.json'
        manifest=dict(scene=row['scene'],captures=row['capture_cache']['path'],raw=read(prepared)['data'],
            combination_policy='all_eligible_once',bundles=[dict(members=[dict(kind='human',plan=summary['pilot_plan'],motion=summary['pilot_motion'],temporary_motion=False)])],
            motion_export={k:config[k] for k in ['human_python','human_cuda_home','cc','cxx','cuda_arch','grid4d_hash_build','human_runtime']},
            purpose='One single-asset diagnostic; not retained training data. Final complete eligible membership and max10 ledger are separate.',
            final_training_group=False,input_review=row['input_review'],binding=row['binding'])
        path=dest/'manifest.json'
        if path.is_file() and read(path)!=manifest and (dest/'pilot/recipe.json').exists():
            # A running/finished immutable render must retain its original spec.
            prior=read(path)
            assert prior['bundles']==manifest['bundles'] and prior['captures']==manifest['captures']
            assert Path(prior['raw']).resolve()==Path(manifest['raw']).resolve()
        else:write(path,manifest)
        write(dest/'diagnostic_scope.json',dict(asset_id=row['asset_id'],instance_token=row['instance_token'],scene=row['scene'],
            input_review=index['summary']['source_input_review'],binding=row['binding'],captures=row['capture_cache'],
            pilot_plan=summary['pilot_plan'],single_capture_diagnostic=True,retained_times_assigned=False,
            final_training_group=False,other_source_candidates_not_finally_excluded=True))
        return dict(scene=row['scene'],asset_id=row['asset_id'],manifest=str(path),groups=1,requested_assets=1,state='prepared_diagnostic_only')
    rows=index['objects']
    assert rows and all(r['status']=='original_action_binding_and_native_actor_ready_for_diagnostic' for r in rows)
    with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(one,rows))
    jobs=[r for r in results if r['state']=='prepared_diagnostic_only']
    for i,r in enumerate(jobs):r['gpu']=gpus[i%len(gpus)]
    queue=dict(renderer='render_object_subsets_v9.py',minimum_free_gib=5,minimum_free_gpu_mib=30000,
        mode='single_capture_diagnostics_not_training_data',jobs=jobs,
        binding_index=dict(path=str(binding_index),sha256=sha(binding_index)),
        preparation_results=results,generation_required=False,retained_times_assigned=False)
    write(out/'queue.json',queue)
    return dict(jobs=len(jobs),deferred=len(results)-len(jobs),gpus=gpus,queue=str(out/'queue.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--human-root',type=Path,required=True);p.add_argument('--gpus',type=int,nargs='+',required=True)
    a=p.parse_args();assert a.gpus and len(set(a.gpus))==len(a.gpus) and set(a.gpus)<=set(range(8))
    print(prepare(a.human_root,a.gpus))
