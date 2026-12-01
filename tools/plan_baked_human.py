"""Plan original human action over supported current full-frame captures."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from baked_human_runtime import interpolate_alignment, sha, write, export


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binding', type=Path, required=True)
    p.add_argument('--captures', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--hasim', type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from image_geometry import require_camera_geometry
    binding = json.loads(a.binding.read_text())
    cache = torch.load(a.captures, map_location='cpu', weights_only=False)
    require_camera_geometry(cache['cameras'])
    meta = cache['result']
    if meta['scene'] != binding['scene'] or meta['step'] != 30000:
        raise ValueError('Require current final checkpoint of the same scene')
    actor = next(x for x in meta['actors'] if x['instance_token'] == binding['instance_token'])
    if actor['gaussians'] <= 0:
        raise ValueError('Human has no removable native ownership')
    index = {Path(path).name: i for i, path in enumerate(cache['images'])}
    plans = []
    skipped = []
    for key, group in sorted(cache['capture_groups'].items(), key=lambda kv: cache['rows'][kv[1]['CAM_FRONT']]['timestamp']):
        rows = []
        for name, token in group.items():
            official = cache['rows'][token]
            i = index[Path(official['filename']).name]
            camera = cache['cameras'][i:i+1]
            if not actor['timestamps'][0] <= float(camera.times.item()) <= actor['timestamps'][-1]:
                break
            try:
                world, slot = interpolate_alignment(binding['alignment'], official['timestamp'], binding['reference_from_native'], binding['frame_count'])
            except ValueError:
                break
            rows.append(dict(camera=name, sample_data_token=token, timestamp_us=official['timestamp'],
                source=str(cache['images'][i]), width=int(camera.width.item()), height=int(camera.height.item()),
                K=camera.get_intrinsics_matrices().tolist(), model_camera_to_world=camera.camera_to_worlds.tolist(),
                world_from_native=world.tolist(), asset_frame=slot))
        if len(rows) != 6:
            skipped.append(key)
            continue
        path = a.output/'plans'/key/'plan.json'
        write(path, dict(instance_token=binding['instance_token'], asset_id=binding['asset_id'],
            capture_group_key=key, rows=rows, baked_human_binding=dict(path=str(a.binding.resolve()), sha256=sha(a.binding)),
            runtime_hasim=str(a.hasim.resolve()),
            policy='Original historical exposure/action alignment; no looping, retiming, root subtraction or extrapolation', quality_approved=False))
        plans.append(path)
    if not plans:
        raise ValueError('No supported current capture bundles')
    # Export one central pilot before committing storage to all baked frames.
    pilot = plans[len(plans)//2]
    motion = pilot.parent/'motion'
    export(pilot, motion, a.hasim)
    write(a.output/'summary.json', dict(scene=meta['scene'], instance_token=binding['instance_token'],
        asset_id=binding['asset_id'], groups=len(plans), camera_observations=len(plans)*6,
        skipped_outside_supported_interval=len(skipped), captures=str(a.captures.resolve()),
        plans=[str(x.resolve()) for x in plans], pilot_plan=str(pilot.resolve()), pilot_motion=str(motion.resolve()),
        temporal_sampling='all_supported_real_capture_groups', quality_approved=False,
        limitation='Current six-camera renderer requires all six exposures in supported interval; partial edge observations not yet exported'))
    print(json.dumps(dict(groups=len(plans), pilot_plan=str(pilot), pilot_motion=str(motion))))


if __name__ == '__main__':
    main()
