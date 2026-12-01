"""Generate reviewed assets for registered scenes while reconstruction is pending.

Registration is a preparation proof, not native Gaussian ownership. Outputs stay
in the experimental batch until the final model and insertion are verified.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from supplement_library_dedup import library_index, split_routes


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def validate_registration(route, extension):
    source = route['source']
    token = source['instance_token']
    prepared_path = extension/'scenes'/route['scene_id']/'prepared.json'
    prepared = read(prepared_path)
    if prepared['scene'] != route['scene_id'] or token not in prepared['editable_instance_tokens']:
        raise ValueError('Instance absent from frozen training registration: ' + token)
    if sha(prepared_path) != source['registration_sha256']:
        raise ValueError('Training registration changed after mask approval')
    data = Path(prepared['data'])/'v1.0-trainval'
    annotations = {r['token']: r for r in read(data/'sample_annotation.json')}
    exposures = {r['token']: r for r in read(data/'sample_data.json')}
    ann = annotations[source['annotation_token']]
    exposure = exposures[source['sample_data_token']]
    if ann['instance_token'] != token or ann['sample_token'] != exposure['sample_token']:
        raise ValueError('Source annotation does not identify the source exposure')
    if exposure['timestamp'] != source['timestamp_us']:
        raise ValueError('Wrong source timestamp')
    if Path(exposure['filename']).name != Path(source['source_image']).name:
        raise ValueError('Wrong physical source image')
    if sha(source['source_image']) != source['source_sha256']:
        raise ValueError('Reviewed source image changed')
    # B0's model interface consumes generated views only. Keep reviewed source
    # masks as provenance without accidentally passing them into that model.
    real_images = route.get('reviewed_source_images', route.get('real_images', []))
    if not real_images:
        raise ValueError('No reviewed real source mask')
    for image in real_images:
        if not image['quality_review']['accepted'] or sha(image['rgba_path']) != image['sha256']:
            raise ValueError('Unapproved or changed real source mask')
        if image['sample_data_token'] != source['sample_data_token']:
            raise ValueError('This batch supports one explicitly reviewed real exposure per asset')
    return dict(instance_token=token, prepared=str(prepared_path),
                registered=True, native_ownership_verified=False,
                required_final_checkpoint=str(extension/'models'/route['scene_id']/
                    'splatad/reconstruction/nerfstudio_models/step-000030000.ckpt'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--extension', type=Path, required=True)
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if not args.gpus or len(set(args.gpus)) != len(args.gpus) or not set(args.gpus) <= set(range(2, 8)):
        parser.error('This registered-scene generation branch uses only physical GPU 2 through 7')
    batch, extension = args.batch.resolve(), args.extension.resolve()
    root = Path(__file__).resolve().parents[1]
    lease = (batch/'.generation.lock').open('a')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    routes = read(batch/'asset_routes.json')
    if sha(batch/'flux_input.json') != routes['flux_input_sha256']:
        raise ValueError('Generation handoff changed')
    proof = [validate_registration(r, extension) for r in routes['assets']]
    write(batch/'registration_verification.json', dict(assets=proof,
        production_eligible=False, next_gate='Final checkpoint native ownership and same-instance insertion'))
    if args.validate_only:
        print(json.dumps(dict(validated=len(proof), native_ownership_verified=False)))
        return
    status = batch/'batch_status.json'
    def update(stage, **extra):
        write(status, dict(stage=stage, updated=time.time(), gpus=args.gpus,
            library_published=False, native_ownership_verified=False, **extra))
    update('waiting_generation_slot', queries=len(proof))
    slot = (root/'experiments/full_frame_20261124/asset_supplement/.eight_gpu_generation.lock').open('a')
    fcntl.flock(slot, fcntl.LOCK_EX)
    if shutil.disk_usage(batch).free < 20 * 2**30:
        update('waiting_disk_reserve')
        raise RuntimeError('20 GiB production disk reserve reached')
    index, evidence = library_index()
    novel, reuse = split_routes(routes['assets'], index)
    write(batch/'live_dedup_at_launch.json', dict(library=evidence, reuse=reuse))
    if reuse:
        raise ValueError('New library overlap: freeze a new subset instead of regenerating existing assets')
    # Explicitly prevent duplicates of the extension demo, including its failed
    # versions: failures require a deliberate repair, not automatic generation.
    demo = {r['instance_token'] for r in read(extension/'asset_demo/accepted_sources.json')}
    if any(r['source']['instance_token'] in demo for r in novel):
        raise ValueError('Candidate already generated in extension demo')
    py = '/mnt/ojc/miniconda3/envs/vllm_vlm/bin/python'
    command = [py, '-u', '-B', '-m', 'asset_extraction.generation',
        '--handoff', str(batch/'flux_input.json'), '--routes', str(batch/'asset_routes.json'),
        '--config', '/mnt/ojc/pre_flux_pipeline/configs/generation.example.json',
        '--work', str(batch/'generation'), '--gpus', *map(str, args.gpus)]
    with (batch/'generation.log').open('a') as log:
        child = subprocess.Popen(command, cwd='/mnt/ojc/pre_flux_pipeline',
            env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4'),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        update('generation_running', pid=child.pid, command=command, queries=len(novel))
        code = child.wait()
    result = read(batch/'generation/generation.json') if (batch/'generation/generation.json').exists() else {}
    ok = code == 0 and result.get('status') == 'generated_pending_curation'
    update('generated_pending_geometry_and_insertion_review' if ok else 'generation_needs_repair',
           returncode=code, counts=result.get('counts', {}))
    if ok:
        subprocess.run(['/usr/bin/python3', str(root/'tools/review_supplement_batch_when_ready.py'),
            '--batch', str(batch), '--gpus', *map(str, args.gpus)], cwd=root, check=True)


if __name__ == '__main__':
    main()
