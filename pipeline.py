"""Portable CPU bootstrap and explicit production launcher (standard library)."""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PREFIXES = {
    '/mnt/ojc/workplace2/splatad_pair/experiments/full_frame_20261124/source': 'source',
    '/mnt/ojc/workplace2/splatad_pair': 'project',
    '/mnt/public_data/nuScenes': 'nuscenes',
    '/mnt/ojc/workplace1/Hasim_trajectory_assets': 'hasim',
    '/mnt/ojc/generated_asset_library': 'assets',
    '/mnt/ojc/workplace1': 'workplace1',
    '/mnt/ojc/workplace2': 'workplace2',
}

def load_config(path):
    config = json.loads(path.read_text())
    paths = {k: (ROOT / v).resolve() for k, v in config['paths'].items()}
    for key in PREFIXES.values():
        if key not in paths:
            raise ValueError('Missing path setting: ' + key)
    return config, paths

def prepare(config, paths):
    dest = paths['project']
    if dest == ROOT or ROOT.is_relative_to(dest):
        raise ValueError('Runtime must not replace repository or its parent')
    if dest.exists():
        raise FileExistsError('Choose a new runtime directory; existing runtime is immutable')
    inventory = json.loads((ROOT / 'docs/source_snapshot.json').read_text())
    rewrites = sorted(PREFIXES, key=len, reverse=True)
    dest.mkdir(parents=True)
    changes = []
    for item in inventory:
        rel = Path(item['path']); src = ROOT / rel; text = src.read_text()
        text = re.sub('|'.join(re.escape(prefix) for prefix in rewrites),
                      lambda match: str(paths[PREFIXES[match.group(0)]]), text)
        out = dest / rel; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(text)
        if text != src.read_text(): changes.append(str(rel))
    # Expose the configured upstream in the location expected by historical tools.
    source_link = dest / 'experiments/full_frame_20261124/source'
    source_link.parent.mkdir(parents=True, exist_ok=True)
    if not source_link.exists(): source_link.symlink_to(paths['source'], target_is_directory=True)
    (dest / 'portability_receipt.json').write_text(json.dumps({'rewritten_files':changes,'paths':{k:str(v) for k,v in paths.items()}},indent=2))
    print('Prepared', dest, 'files:', len(inventory))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'config/server.example.json')
    sub = p.add_subparsers(dest='action', required=True)
    sub.add_parser('prepare'); sub.add_parser('doctor')
    sub.add_parser('validate'); sub.add_parser('run')
    a = p.parse_args(); c, paths = load_config(a.config)
    if a.action == 'prepare': return prepare(c, paths)
    if a.action == 'doctor':
        required = ['project','source','nuscenes','hasim']
        missing = [k for k in required if not paths[k].exists()]
        print(json.dumps({'python':c['python'],'paths':{k:{'path':str(v),'exists':v.exists()} for k,v in paths.items()},'missing_required':missing},indent=2))
        return 1 if missing else 0
    queue = (ROOT / c['queue']).resolve()
    if not queue.is_file(): raise FileNotFoundError('Provide a frozen production queue: '+str(queue))
    cmd = [c['python'], '-B', 'tools/run_rigid_dataset_pipeline.py', '--queue', str(queue)]
    if a.action == 'validate': cmd += ['--validate-only']
    else:
        cmd += ['--shared-gpus',*[str(g) for g in c['gpu_ids']], '--maximum-workers',str(c['maximum_workers']), '--minimum-free-gpu-mib',str(c['minimum_free_gpu_mib'])]
    env = os.environ.copy(); env['PYTHONPATH'] = os.pathsep.join([str(paths['source']),str(paths['project']),env.get('PYTHONPATH','')])
    return subprocess.call(cmd, cwd=paths['project'], env=env)

if __name__ == '__main__':
    sys.exit(main())
