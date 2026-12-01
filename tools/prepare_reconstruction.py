"""Prepare scene-local metadata and an isolated, editable-instance SplatAD fork.

No images or checkpoint weights are copied, and shared upstream code is untouched.
The explicit target registry preserves stationary instances during training and
must also be used when recovering camera/actor metadata for inference.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil


def full_frame_parser(text):
    """Disable both standard and sequence-specific crops in a new source fork."""
    start = text.index('CAMERA_TO_BOTTOM_RIGHT_CROP = {')
    end = text.index('DEFAULT_IMAGE_HEIGHT = 900', start)
    text = text[:start] + '# Full-frame nuScenes: retain the complete sensor image for every camera.\n' + text[end:]
    for dimension, index in [('HEIGHT', 0), ('WIDTH', 1)]:
        old = f'DEFAULT_IMAGE_{dimension} - SEQ_CAMERA_TO_BOTTOM_RIGHT_CROP[self.config.sequence][camera[4:]][{index}]'
        if text.count(old) != 1:
            raise ValueError('Upstream crop implementation changed; inspect before preparing a snapshot')
        text = text.replace(old, f'DEFAULT_IMAGE_{dimension}')
    anchor = '                filenames.append(self.config.data / sample_data["filename"])\n'
    if text.count(anchor) != 1:
        raise ValueError('Upstream camera construction changed')
    text = text.replace(anchor,
        '                if (sample_data["height"], sample_data["width"]) != (DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH):\n'
        '                    raise ValueError("Expected full 900x1600 nuScenes sensor image: " + sample_data["filename"])\n' + anchor)
    return text


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def make_snapshot(source, output):
    source = source.resolve()
    files = sorted((source / 'nerfstudio').rglob('*.py'))
    digest = hashlib.sha256(b''.join(str(p.relative_to(source)).encode() + p.read_bytes() for p in files)).hexdigest()
    if output.exists():
        raise ValueError('Use a new immutable source snapshot directory')
    shutil.copytree(source / 'nerfstudio', output / 'nerfstudio', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(source / 'LICENSE', output / 'LICENSE')
    parser = output / 'nerfstudio/data/dataparsers/nuscenes_dataparser.py'
    text = parser.read_text()
    anchor = '    include_deformable_actors: bool = True\n'
    assert text.count(anchor) == 1
    text = text.replace(anchor, '    editable_instance_tokens: Tuple[str, ...] = ()\n'
                        '    """Explicit official instances retained even when stationary; train/inference contract."""\n'
                        + anchor)
    old = '            if stationary or not _is_label_allowed(traj_list[0]["label"], allowed_classes):\n'
    assert text.count(old) == 1
    text = text.replace(old, '            requested = instance_token in self.config.editable_instance_tokens\n'
                        '            if not requested and (stationary or not _is_label_allowed(traj_list[0]["label"], allowed_classes)):\n')
    text = full_frame_parser(text)
    parser.write_text(text)
    write(output / 'snapshot.json', dict(upstream=str(source), upstream_python_sha256=digest,
          patched_parser_sha256=hashlib.sha256(parser.read_bytes()).hexdigest(),
          change='Explicit editable instances and full 900x1600 sensor frames for all six cameras; standard and special crops removed',
          image_geometry=dict(mode='full_frame', height=900, width=1600, crop_xyxy=[0,0,1600,900], resize=False, padding=False),
          quality_status='Requires native actor recovery and removal verification after training'))


def prepare(raw, inventory, names, output, *, summary_name='prepared_scenes.json'):
    if Path(summary_name).name != summary_name or not summary_name.endswith('.json'):
        raise ValueError('Preparation summary must be a JSON filename inside the output directory')
    version = raw / 'v1.0-trainval'
    read = lambda name: json.loads((version / (name + '.json')).read_text())
    scenes = {x['name']: x for x in read('scene')}
    samples = read('sample')
    annotations = read('sample_annotation')
    instances = read('instance')
    sensors = {x['token']: x['channel'] for x in read('sensor')}
    calib = {x['token']: sensors[x['sensor_token']] for x in read('calibrated_sensor')}
    requested_sample_tokens = {x['token'] for x in samples if x['scene_token'] in {scenes[n]['token'] for n in names}}
    streams = [x for x in read('sample_data') if x['sample_token'] in requested_sample_tokens
               and (calib[x['calibrated_sensor_token']].startswith('CAM_') or calib[x['calibrated_sensor_token']]=='LIDAR_TOP')]
    pose_tokens = {x['ego_pose_token'] for x in streams}
    poses = [x for x in read('ego_pose') if x['token'] in pose_tokens]
    assets = json.loads(inventory.read_text())['assets']
    results = []
    for name in names:
        destination = output / name
        if destination.exists():
            raise ValueError('Preparation already exists; inspect it rather than overwrite: ' + str(destination))
        selected = [x for x in samples if x['scene_token']==scenes[name]['token']]
        tokens = {x['token'] for x in selected}
        frames = [dict(x) for x in streams if x['sample_token'] in tokens]
        frame_tokens = {x['token'] for x in frames}
        for x in frames:
            for direction in ['prev', 'next']:
                if x[direction] and x[direction] not in frame_tokens:
                    raise ValueError('Incomplete real sensor chain: ' + x['token'])
            path = Path(x['filename'])
            if path.is_absolute() or '..' in path.parts or not (raw/path).is_file():
                raise ValueError('Missing or invalid source sensor file: ' + str(path))
        selected_annotations = [x for x in annotations if x['sample_token'] in tokens]
        selected_instances = {x['instance_token'] for x in selected_annotations}
        linked = [x for x in assets if x['scene']==name and x['identity_verified']]
        targets = sorted({x['instance_token'] for x in linked})
        counts = Counter(x['instance_token'] for x in selected_annotations)
        if not targets or not set(targets) <= selected_instances:
            raise ValueError('Scene identity registry mismatch')
        # A singleton has no supported motion interval; retain its exclusion receipt.
        usable = [t for t in targets if counts[t] >= 2]
        selected_poses = {x['ego_pose_token'] for x in frames}
        tables = dict(scene=[scenes[name]], sample=selected, sample_data=frames,
                      sample_annotation=selected_annotations,
                      instance=[x for x in instances if x['token'] in selected_instances],
                      ego_pose=[x for x in poses if x['token'] in selected_poses])
        data = destination / 'data'
        for table, rows in tables.items():
            write(data / 'v1.0-trainval' / (table+'.json'), rows)
        for table in ['category','attribute','visibility','sensor','calibrated_sensor','log','map']:
            shutil.copy2(version/(table+'.json'), data/'v1.0-trainval'/(table+'.json'))
        for folder in ['samples','sweeps','maps']:
            (data/folder).symlink_to(raw/folder, target_is_directory=True)
        record = dict(scene=name, raw=str(raw), data=str(data.resolve()), assets=linked,
                      editable_instance_tokens=usable,
                      excluded_singleton_instances=[t for t in targets if t not in usable],
                      exposures_by_channel=dict(Counter(calib[x['calibrated_sensor_token']] for x in frames)),
                      source_inventory_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest(),
                      all_sensor_files_present=True, quality_approved=False)
        write(destination/'prepared.json', record)
        results.append({k:v for k,v in record.items() if k!='assets'})
    write(output/summary_name, results)
    return results


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--snapshot',type=Path,required=True)
    a=p.parse_args()
    result=prepare(a.raw.resolve(),a.inventory,a.scenes,a.output.resolve())
    make_snapshot(a.upstream,a.snapshot)
    print(json.dumps([dict(scene=x['scene'],instances=len(x['editable_instance_tokens']),exposures=x['exposures_by_channel']) for x in result]))
