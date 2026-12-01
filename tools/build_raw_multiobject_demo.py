"""Source-first nuScenes candidate demos, with no dependency on asset availability.

Projected boxes are proposals, not segmentation masks or insertion approvals.
All qualifying instances at a capture are kept; cross-camera copies share IDs.
"""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.spatial.transform import Rotation, Slerp
from tools.raw_source_candidate_policy import size_rejection, reviewed_rejection, POLICY_PATH
from tools.source_track_policy import category_enabled

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/full_frame_20261124'
RAW = Path('/mnt/public_data/nuScenes')
CAMERAS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
           'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
COLORS = ['#40e0d0', '#ffbf40', '#ff78ac', '#9ee558', '#b39dff', '#5abfff',
          '#ff825a', '#f4e560', '#f58fff', '#8df1b8', '#bfcaff', '#ffd2a1']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def rot(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]])


def font(size):
    import matplotlib
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / 'fonts/ttf/DejaVuSans.ttf'), size)


def load_scene(name):
    p = RUN / 'scenes' / name / 'prepared.json'
    if not p.exists():
        p = RUN / 'extensions/complex_environment30_20261125/scenes' / name / 'prepared.json'
    prepared = read(p)
    meta = Path(prepared['data']) / 'v1.0-trainval'
    tables = {n: read(meta / (n + '.json')) for n in
              ['sample', 'sample_data', 'sample_annotation', 'calibrated_sensor',
               'ego_pose', 'sensor', 'instance', 'category', 'scene', 'log']}
    idx = {n: {r['token']: r for r in rows} for n, rows in tables.items()}
    tracks = defaultdict(list)
    anns = defaultdict(list)
    for ann in tables['sample_annotation']:
        tracks[ann['instance_token']].append(ann)
        anns[ann['sample_token']].append(ann)
    for track in tracks.values():
        track.sort(key=lambda a: idx['sample'][a['sample_token']]['timestamp'])
    camera_groups = defaultdict(dict)
    frames = defaultdict(list)
    for sd in tables['sample_data']:
        calib = idx['calibrated_sensor'][sd['calibrated_sensor_token']]
        channel = idx['sensor'][calib['sensor_token']]['channel']
        if channel not in CAMERAS:
            continue
        frames[channel].append(sd)
        if sd['is_key_frame']:
            camera_groups[sd['sample_token']][channel] = sd
    for rows in frames.values():
        rows.sort(key=lambda sd: sd['timestamp'])
    return dict(name=name, prepared=p, meta=meta, idx=idx, tracks=tracks,
                anns=anns, groups=camera_groups, frames=frames)


def exposure_pose(scene, ann, timestamp):
    track = scene['tracks'][ann['instance_token']]
    times = np.array([scene['idx']['sample'][r['sample_token']]['timestamp'] for r in track])
    k = int(np.searchsorted(times, timestamp))
    if not 0 < k < len(times):
        # Do not extrapolate an object outside its actual annotation support.
        if timestamp in times:
            a = track[int(np.where(times == timestamp)[0][0])]
            return np.array(a['translation']), rot(a['rotation']), a['size']
        return None
    a, b = track[k-1], track[k]
    f = float((timestamp-times[k-1])/(times[k]-times[k-1]))
    pos = np.array(a['translation'])*(1-f)+np.array(b['translation'])*f
    rs = Rotation.from_quat(np.stack([rot(a['rotation']).as_quat(), rot(b['rotation']).as_quat()]))
    return pos, Slerp([0, 1], rs)([f])[0], np.array(a['size'])*(1-f)+np.array(b['size'])*f


def project(scene, ann, sd, channel, minimum_in_frame_fraction=.60):
    if not 0 < minimum_in_frame_fraction <= 1:
        raise ValueError('minimum_in_frame_fraction must be in (0, 1]')
    idx = scene['idx']
    category = idx['category'][idx['instance'][ann['instance_token']]['category_token']]['name']
    if not category_enabled(category):
        return None
    human = category in ['human.pedestrian.adult', 'human.pedestrian.construction_worker',
                         'human.pedestrian.child', 'human.pedestrian.police_officer']
    vehicle = category.startswith(('vehicle.car', 'vehicle.truck', 'vehicle.bus', 'vehicle.trailer', 'vehicle.construction'))
    obstacle = category in ['movable_object.barrier', 'movable_object.trafficcone']
    if not (human or vehicle or obstacle):
        return None
    pose = exposure_pose(scene, ann, sd['timestamp'])
    if pose is None:
        return None
    pos, orient, size = pose
    w, l, h = size
    corners = np.array(list(itertools.product([-l/2,l/2],[-w/2,w/2],[-h/2,h/2])))
    world = orient.apply(corners) + pos
    calib = idx['calibrated_sensor'][sd['calibrated_sensor_token']]
    ego = idx['ego_pose'][sd['ego_pose_token']]
    camera_rotation = rot(ego['rotation']) * rot(calib['rotation'])
    camera_center = rot(ego['rotation']).apply(calib['translation']) + ego['translation']
    local = camera_rotation.inv().apply(world-camera_center)
    if np.any(local[:,2] <= .2):
        return None
    xy = local @ np.array(calib['camera_intrinsic']).T
    uv = xy[:,:2]/xy[:,2:]
    lo, hi = uv.min(0), uv.max(0)
    clo, chi = np.maximum(lo, [0,0]), np.minimum(hi, [1600,900])
    wh = chi-clo
    if np.any(wh <= 0):
        return None
    fraction = float(wh.prod()/max((hi-lo).prod(), 1e-8))
    vis = int(ann['visibility_token'])
    if vis < (3 if human else 2) or fraction < minimum_in_frame_fraction:
        return None
    # Native pixels, never enlarged crop pixels. This only rejects small boxes;
    # a surviving box is not proof of useful foreground or asset suitability.
    if size_rejection(category, [*clo.tolist(), *chi.tolist()]):
        return None
    if human and (wh[1] < 100 or wh[0] < 20):
        return None
    if reviewed_rejection(scene['name'], ann['instance_token'], ann['sample_token'], sd['token']):
        return None
    source = RAW / sd['filename']
    if not source.is_file():
        return None
    return dict(instance_token=ann['instance_token'], category=category, human=human,
                camera=channel, source=str(source), sample_data_token=sd['token'],
                timestamp_us=sd['timestamp'], sample_token=ann['sample_token'],
                annotation_token=ann['token'], bbox_xyxy=[*clo.tolist(),*chi.tolist()],
                bbox_unclipped_xyxy=[*lo.tolist(), *hi.tolist()],
                projected_area_pixels=float(wh.prod()), in_frame_fraction=fraction,
                visibility_token=vis, distance_m=float(np.linalg.norm(pos-camera_center)),
                score=float(wh.prod())*fraction*vis/4,
                size_wlh_m=list(size), translation_world_m=pos.tolist(),
                rotation_world_wxyz=orient.as_quat()[[3,0,1,2]].tolist(),
                calibrated_sensor_token=sd['calibrated_sensor_token'], ego_pose_token=sd['ego_pose_token'],
                camera_intrinsic=calib['camera_intrinsic'], sensor_to_ego=calib,
                ego_to_world=ego)


def candidates(scene):
    rows = []
    for sample, group in scene['groups'].items():
        if set(group) != set(CAMERAS):
            continue
        members = []
        for ann in scene['anns'][sample]:
            views = [v for c in CAMERAS if (v := project(scene, ann, group[c], c))]
            if views:
                views.sort(key=lambda v:v['score'], reverse=True)
                members.append(dict(instance_token=ann['instance_token'], category=views[0]['category'],
                                    selected_view=views[0], source_views=views))
        if len(members) < 2:
            continue
        # Count all candidates, but prefer useful visible area over many tiny boxes.
        quality = sum(min(m['selected_view']['score']/20000, 2.0) for m in members)
        rows.append(dict(scene=scene['name'], sample_token=sample,
                         timestamp_us=scene['idx']['sample'][sample]['timestamp'],
                         members=members, score=quality, instances=len(members)))
    return sorted(rows, key=lambda x:(x['score'],x['instances']), reverse=True)


def draw_demo(scene, row, output, decisions=None):
    output.mkdir(parents=True, exist_ok=True)
    decisions = decisions or {}
    rejected = []
    members = []
    ordered = sorted(row['members'], key=lambda x:(CAMERAS.index(x['selected_view']['camera']), -x['selected_view']['score']))
    for original_index, m in enumerate(ordered, 1):
        if m['instance_token'] in decisions:
            rejected.append(dict(instance_token=m['instance_token'], demo_id=m.get('demo_id', f'O{original_index:02d}'), reason=decisions[m['instance_token']]))
        else:
            # Published review IDs must survive subsequent removals.
            m = dict(m, demo_id=m.get('demo_id', f'O{original_index:02d}'))
            members.append(m)
    canvas = Image.new('RGB', (1920, 1210), '#121923')
    d = ImageDraw.Draw(canvas)
    d.text((20,12), f"{row['scene']} | {len(members)} real instances | ONE joint insertion candidate", font=font(27), fill='white')
    d.text((20,49), f"RAW nuScenes | sample {row['sample_token']} | source boxes, not insertion results", font=font(19), fill='#b8c7d8')
    group = scene['groups'][row['sample_token']]
    for ci, c in enumerate(CAMERAS):
        sd = group[c]
        image = Image.open(RAW/sd['filename']).convert('RGB')
        imdraw = ImageDraw.Draw(image)
        for mi, m in enumerate(members):
            v = next((v for v in m['source_views'] if v['camera']==c), None)
            if not v: continue
            box = v['bbox_xyxy']; color=COLORS[mi % len(COLORS)]
            imdraw.rectangle(box,outline=color,width=6)
            label=m['demo_id'];x,y=box[:2]; y=max(0,y-38)
            imdraw.rectangle([x,y,x+80,y+38], fill=color)
            imdraw.text((x+5,y),label,font=font(28),fill='#111111')
        image.save(output/(c+'_annotated.jpg'), quality=94)
        tile=image.resize((640,360))
        x,y=(ci%3)*640, 90+(ci//3)*410
        canvas.paste(tile,(x,y+35))
        d.text((x+10,y),c,font=font(20),fill='white')
        d.text((x+10,y+396),f"exposure: {sd['timestamp']} us",font=font(15),fill='#b8c7d8')
    d.text((20,945),'Same ID across cameras = one physical instance. All outlined members belong to one combination.',font=font(20),fill='white')
    d.text((20,980),'Source eligibility is separate from asset generation, mask validation and reconstruction ownership.',font=font(20),fill='#b8c7d8')
    d.text((20,1020),f"Reference timestamp: {row['timestamp_us']} us. Preview only; no 6 Hz default has been fixed.",font=font(20),fill='#b8c7d8')
    canvas=canvas.crop((0,0,1920,1060));canvas.save(output/'six_cameras.jpg',quality=94)
    cols=4; cellw,cellh=440,310
    sheet=Image.new('RGB',(cols*cellw,70+((len(members)+cols-1)//cols)*cellh),'#121923')
    sd=ImageDraw.Draw(sheet);sd.text((15,15),f"{row['scene']} | same-capture raw crops | {len(members)} instances",font=font(27),fill='white')
    for mi,m in enumerate(members):
        v=m['selected_view']; image=Image.open(v['source']).convert('RGB');x0,y0,x1,y1=v['bbox_xyxy'];pad=8
        box=(max(0,int(x0)-pad),max(0,int(y0)-pad),min(1600,int(x1)+pad),min(900,int(y1)+pad))
        crop=image.crop(box);crop.save(output/(m['demo_id']+'_raw_crop.jpg'),quality=97)
        m['raw_crop_path']=str((output/(m['demo_id']+'_raw_crop.jpg')).resolve())
        m['raw_crop_box_xyxy']=box
        crop=ImageOps.contain(crop,(420,230))
        x,y=(mi%cols)*cellw,70+(mi//cols)*cellh
        sheet.paste(crop,(x+(cellw-crop.width)//2,y+30+(230-crop.height)//2))
        sd.text((x+10,y+3),f"{m['demo_id']}  {m['category'].split('.')[-1]}  {v['distance_m']:.1f} m",font=font(19),fill=COLORS[mi%len(COLORS)])
        sd.text((x+10,y+264),v['camera']+' / '+m['instance_token'][:8],font=font(16),fill='white')
        sd.text((x+10,y+287),f'Native box: {x1-x0:.0f} x {y1-y0:.0f} px (before resize)',font=font(14),fill='#b8c7d8')
    sheet.save(output/'object_crops.jpg',quality=95)
    result=dict(row,members=members,instances=len(members),excluded_after_source_review=rejected,
                source_status='raw_source_candidate_not_asset_or_insertion_approval',
                combination_policy='all_eligible_once', image_geometry=dict(height=900,width=1600),
                asset_library_used_for_selection=False,
                source_candidate_policy=str(POLICY_PATH),
                exposures=[dict(camera=c, sample_data_token=group[c]['token'],timestamp_us=group[c]['timestamp'],source=str(RAW/group[c]['filename'])) for c in CAMERAS])
    write(output/'candidate.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenes',nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ranks',type=int,default=1)
    a=p.parse_args()
    from tools.full_frame_inventory import HISTORICAL_EXCLUSIONS
    from tools.scene_exclusions import excluded_scenes
    excluded=set(HISTORICAL_EXCLUSIONS)|set(excluded_scenes())
    summary=[]
    for name in a.scenes:
        if name in excluded:raise ValueError('Excluded scene: '+name)
        scene=load_scene(name);rows=candidates(scene)
        write(a.output/name/'ranked_centers.json',rows)
        for i,row in enumerate(rows[:a.ranks]):
            result=draw_demo(scene,row,(a.output/name/f'center_{i:02d}').resolve())
            summary.append(dict(scene=name,rank=i,instances=result['instances'],score=result['score'],
                                sample_token=row['sample_token']))
        print(name,[(r['instances'],round(r['score'],2)) for r in rows[:a.ranks]],flush=True)
    write(a.output/'summary.json',summary)


if __name__=='__main__':main()
