"""Restore a deleted vehicle from a reviewed original-instance RGBA source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--render-only', action='store_true')
    a = p.parse_args()
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    job = json.loads(a.job.read_text())
    out = a.job.parent / 'generation'
    out.mkdir(exist_ok=True)
    status = out / 'status.json'
    def update(phase, **kw):
        write(status, dict(phase=phase, pid=os.getpid(), updated=time.time(), **kw))
    try:
        view = job['view']
        if job['mask_review_status'] != 'accepted_for_recovery':
            raise ValueError('Missing source-mask review')
        for path, digest in [(view['rgba_path'], view['sha256']), (view['source'], view['source_sha256']),
                             (view['mask_path'], view['mask_sha256'])]:
            if sha(path) != digest:
                raise ValueError('Reviewed source changed: ' + path)
        while shutil.disk_usage(out).free / 2**30 < 6:
            update('waiting_disk', reserve_gib=5, estimated_job_gib=1)
            time.sleep(30)
        sys.path.insert(0, '/mnt/ojc/pre_flux_pipeline')
        if a.render_only:
            import importlib.util
            if importlib.util.find_spec('plyfile') is None:
                spec = importlib.util.spec_from_file_location('plyfile', '/mnt/ojc/miniconda3/envs/vllm_vlm/lib/python3.10/site-packages/plyfile.py')
                module = importlib.util.module_from_spec(spec)
                sys.modules['plyfile'] = module
                spec.loader.exec_module(module)
            from asset_extraction.export import render_evidence
            from asset_cuda_runtime import initialize_asset_cuda
            result = json.loads((out/'result.json').read_text())
            axis = json.loads((out/'axis.json').read_text())
            if result['job_sha256'] != sha(a.job) or sha(out/'axis.ply') != axis['sha256']:
                raise ValueError('Source job or canonical review payload changed')
            update('rendering_geometry_evidence')
            initialize_asset_cuda()
            # The SplatAD fork adds a required velocity argument to gsplat.
            # These orbit previews are static; adapt only this local process.
            import torch
            import gsplat
            from gsplat.rendering import rasterization as native_rasterization
            def static_rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, **kwargs):
                return native_rasterization(means=means, velocities=torch.zeros_like(means),
                    quats=quats, scales=scales, opacities=opacities, colors=colors,
                    viewmats=viewmats, Ks=Ks, width=width, height=height, **kwargs)
            gsplat.rasterization = static_rasterization
            if not (out/'renders/render.json').exists():
                render_evidence(out/'axis.ply', out/'renders', size=320)
            update('awaiting_heading_and_insertion_check', raw_sha256=result['raw_sha256'],
                   evidence=str(out/'renders/evidence.jpg'), quality_approved=False)
            return
        from asset_extraction.generation import load_reconstruction, save_gaussian
        from asset_extraction.export import canonicalize_raw, render_evidence
        from PIL import Image
        import torch
        torch.set_num_threads(4)
        config = json.loads(Path('/mnt/ojc/pre_flux_pipeline/configs/generation.example.json').read_text())
        torch.hub.set_dir(str(Path(config['torch_home']) / 'hub'))
        if not (Path(torch.hub.get_dir()) / 'checkpoints/dinov2_vitl14_reg4_pretrain.pth').is_file():
            raise FileNotFoundError('Local DINO weights required; no automatic download')
        raw = out / 'raw.ply'
        result_path = out / 'result.json'
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result['job_sha256'] != sha(a.job) or sha(raw) != result['raw_sha256']:
                raise ValueError('Recovery result or source job changed')
        else:
            if raw.exists():
                raise ValueError('Uncommitted raw asset exists; inspect before retry')
            update('loading_local_asset_model')
            started = time.time()
            pipe = load_reconstruction(config, 'B0')
            im = pipe.preprocess_image(Image.open(view['rgba_path']).convert('RGBA'))
            update('generating')
            with torch.inference_mode():
                generated = pipe.run(im, seed=config['seed'], formats=['gaussian'], preprocess_image=False)
            save_gaussian(generated['gaussian'][0], raw)
            result = dict(job_sha256=sha(a.job), scene=job['scene'], instance_token=job['instance_token'],
                previous_asset_id=job['previous_asset_id'], raw_path=str(raw), raw_sha256=sha(raw),
                route='B0', source=view, seed=config['seed'], seconds=time.time()-started,
                input_mode='single_reviewed_original_instance_rgba', exact_old_payload_restored=False,
                identity_binding_reused=True, quality_approved=False, library_published=False)
            write(result_path, result)
            del generated, pipe
            torch.cuda.empty_cache()
        update('rendering_geometry_evidence')
        axis_path = out / 'axis.json'
        if not axis_path.exists():
            axis = canonicalize_raw(raw, out/'axis.ply', route='B0', category='car')
            axis['sha256'] = sha(out/'axis.ply')
            write(axis_path, axis)
        else:
            axis = json.loads(axis_path.read_text())
            if sha(out/'axis.ply') != axis['sha256']:
                raise ValueError('Canonical review asset changed')
        subprocess.run(['/mnt/ojc/miniconda3/envs/nuscenes_localization_v2_splatad/bin/python',
            '-u', '-B', str(Path(__file__).resolve()), '--job', str(a.job), '--render-only'], check=True)
    except Exception as exc:
        update('failed', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
