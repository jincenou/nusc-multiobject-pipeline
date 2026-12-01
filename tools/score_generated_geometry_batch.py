"""Batch machine evidence for generated geometry; never claims a visual review.

Compare the real masked source with 16 existing orbit renders. Official object
and camera poses supply the expected azimuth for the two possible front ends.
This produces scores and integrity checks, not a publication or regeneration.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def configure_execution(args):
    """Honor the current cohort's CPU policy before importing torch or loading a model."""
    requested = args.device
    batch = args.batch.resolve()
    policy = batch.parent.parent/'parallel_resource_authorization_20261130.json'
    evidence = None
    if batch.parent.name == 'generation_batches' and policy.is_file():
        config = read(policy)
        if config.get('geometry_scoring_device') == 'cpu':
            args.device = 'cpu'
            args.cpu_threads = min(int(config.get('geometry_scoring_cpu_threads', args.cpu_threads)), 8)
            if args.cpu_threads < 1:
                raise ValueError('CPU scoring requires at least one thread')
            args.batch_size = min(args.batch_size, 8)
            evidence = dict(path=str(policy), sha256=sha(policy))
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    return dict(requested_device=requested, effective_device=args.device,
                cpu_threads=args.cpu_threads, batch_size=args.batch_size,
                policy=evidence)


def rotation(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError('Invalid official pose quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def source_azimuth(view):
    ego, sensor = view['ego_to_world'], view['sensor_to_ego']
    camera = np.asarray(ego['translation']) + rotation(ego['rotation']) @ np.asarray(sensor['translation'])
    local = rotation(view['rotation_world_wxyz']).T @ (camera - np.asarray(view['translation_world_m']))
    if not np.isfinite(local).all() or np.linalg.norm(local[:2]) < 1e-6:
        raise ValueError('Camera direction is undefined')
    degrees = float(math.degrees(math.atan2(local[1], local[0])) % 360)
    return 0.0 if abs(degrees-360) < 1e-10 else degrees


def opposing_scores(similarities, azimuth):
    """Periodic interpolation respects the official viewing direction."""
    values = np.asarray(similarities, dtype=float)
    if values.shape != (16,) or not np.isfinite(values).all():
        raise ValueError('Expected sixteen finite view similarities')
    def sample(degrees):
        point = (degrees % 360) / 22.5
        lo = math.floor(point); fraction = point-lo
        return float(values[lo % 16]*(1-fraction) + values[(lo+1) % 16]*fraction)
    scores = {front: sample(azimuth+offset) for front, offset in [('A', 0), ('B', 180)]}
    front = max(scores, key=scores.get)
    return dict(front=front, scores=scores, margin=abs(scores['A']-scores['B']))


def aligned_gt_dimensions(size_wlh, category):
    w,l,h=size_wlh
    # Geometric obstacles are canonicalized along their longest horizontal
    # axis. nuScenes barriers often store that extent as width, not length.
    if category in {'barrier','trash_can'}:
        return np.asarray([max(w,l),min(w,l),h],dtype=float)
    return np.asarray([l,w,h],dtype=float)


def normalized_image(image, mask=None):
    rgb = np.asarray(image.convert('RGB'))
    if mask is None:
        mask = np.max(np.abs(rgb.astype(float)-128), axis=2) > 18
    yy, xx = np.where(mask)
    if len(xx) < 16:
        raise ValueError('No usable foreground for embedding')
    box = (max(0,int(xx.min())-5), max(0,int(yy.min())-5),
           min(image.width,int(xx.max())+6), min(image.height,int(yy.max())+6))
    im = ImageOps.pad(image.convert('RGB').crop(box), (224,224),
                      method=Image.Resampling.BICUBIC, color=(128,128,128))
    return np.asarray(im).transpose(2,0,1).copy()


def collect(batch, camera_metadata=None):
    generation = read(batch/'generation/generation.json')
    selected = {r['instance_token']: r for r in read(batch/'selected.json')}
    segments = {r['instance_token']: r for r in read(batch/'segmented_assets.json')}
    rows, images, held = [], [], []
    for asset in generation['assets']:
        if asset.get('status') != 'generated':
            held.append(dict(item_index=asset['item_index'],reason='generation_not_complete'));continue
        try:
            token = asset['source']['instance_token'];folder=batch/'asset_review'/f"asset_{asset['item_index']:05d}"
            axis=read(folder/'axis.json');render=read(folder/'renders/render.json')
            assert sha(asset['raw_path'])==asset['raw_sha256']==axis['raw_sha256'], 'Raw payload changed'
            assert sha(folder/'axis.ply')==axis['sha256']==render['ply_sha256'], 'Preview payload changed'
            assert render['all_16_nonempty'] and len(render['foreground_pixels'])==16, 'Missing rendered view'
            assert axis['validation']['gaussian_count']>0, 'Empty geometry'
            view=next(v for v in segments[token]['views'] if v['sample_data_token']==asset['source']['sample_data_token'])
            if 'ego_to_world' not in view:
                view={**selected[token]['selected_view'],**view}
            if 'ego_to_world' not in view and camera_metadata:
                extra=camera_metadata['views'][view['sample_data_token']]
                assert extra['source_sha256']==view['source_sha256'], 'Camera sidecar source changed'
                assert extra['ego_pose_token']==view['ego_pose_token']
                assert extra['calibrated_sensor_token']==view['calibrated_sensor_token']
                view={**view,**{k:extra[k] for k in ['camera_intrinsic','sensor_to_ego','ego_to_world']}}
            assert sha(view['rgba_path'])==view['sha256'], 'Source mask crop changed'
            azimuth=source_azimuth(view)
            w,l,h=view['size_wlh_m'];dimensions=np.asarray(axis['size_xyz'],dtype=float)
            assert np.isfinite(dimensions).all() and (dimensions>0).all()
            ratios=dimensions/aligned_gt_dimensions([w,l,h],asset['category']);distortion=float(ratios.max()/ratios.min())
            source=Image.open(view['rgba_path']).convert('RGBA');mask=np.asarray(source.getchannel('A'))>0
            background=Image.new('RGB',source.size,(128,128,128));background.paste(source,mask=source.getchannel('A'))
            start=len(images);images.append(normalized_image(background,mask))
            sheet=Image.open(render['evidence']).convert('RGB');size=render['resolution']
            assert sheet.size==(size*4,(size+24)*4)
            for i in range(16):
                x,y=(i%4)*size,(i//4)*(size+24)+24
                images.append(normalized_image(sheet.crop((x,y,x+size,y+size))))
            rows.append(dict(item_index=asset['item_index'],obj_id=asset['obj_id'],instance_token=token,
                category=asset['category'],start=start,source_azimuth_deg=azimuth,
                source_image=dict(path=view['rgba_path'],sha256=view['sha256']),
                raw_sha256=asset['raw_sha256'],axis_sha256=axis['sha256'],render_evidence=dict(path=render['evidence'],sha256=sha(render['evidence'])),
                geometry_integrity_passed=True,aspect_distortion_to_gt=distortion,
                gt_axis_comparison='longest_horizontal_axis' if asset['category'] in {'barrier','trash_can'} else 'semantic_length_width_height',
                foreground_pixel_range=[min(render['foreground_pixels']),max(render['foreground_pixels'])]))
        except (AssertionError,ValueError,KeyError,StopIteration,FileNotFoundError) as e:
            held.append(dict(item_index=asset['item_index'],reason=str(e),error_type=type(e).__name__))
    return rows,images,held


def run(args):
    execution = configure_execution(args)
    import torch
    torch.set_num_threads(args.cpu_threads)
    print('geometry scoring device:', args.device, flush=True)
    report=read(args.research_report)['feature_extraction'];weights=Path(report['weights'])
    assert sha(weights)==report['weights_sha256'], 'DINO weights changed'
    camera_metadata=read(args.camera_metadata) if args.camera_metadata else None
    rows,images,held=collect(args.batch,camera_metadata)
    args.output.mkdir(parents=True,exist_ok=True)
    identity=dict(batch=str(args.batch.resolve()),generation_sha256=sha(args.batch/'generation/generation.json'),
        sources=[r['source_image'] for r in rows],renders=[r['render_evidence'] for r in rows],weights_sha256=sha(weights),
        preprocessing='foreground_bbox_pad5_grey128_letterbox224_v1',
        numerical_backend='cuda_bfloat16' if args.device.startswith('cuda') else 'cpu_float32',
        camera_metadata_sha256=sha(args.camera_metadata) if args.camera_metadata else None)
    cache=args.output/('features_'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()+'.npz')
    started=time.monotonic()
    if cache.exists():features=np.load(cache)['features']
    elif images:
        sys.path.insert(0,report['repo']);from dinov2.hub.backbones import dinov2_vitl14_reg
        model=dinov2_vitl14_reg(pretrained=False)
        model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        model.eval().to(args.device)
        mean=torch.tensor([.485,.456,.406],device=args.device)[None,:,None,None]
        std=torch.tensor([.229,.224,.225],device=args.device)[None,:,None,None]
        vectors=[]
        with torch.inference_mode():
            for start in range(0,len(images),args.batch_size):
                data=torch.from_numpy(np.stack(images[start:start+args.batch_size])).to(args.device).float()/255
                if args.device.startswith('cuda'):
                    with torch.autocast('cuda',dtype=torch.bfloat16):z=model((data-mean)/std)
                else:z=model((data-mean)/std)
                vectors.append(z.float().cpu().numpy())
                print('embedded',min(start+args.batch_size,len(images)),'/',len(images),flush=True)
        features=np.concatenate(vectors);np.savez_compressed(cache,features=features)
    else:features=np.empty((0,1024))
    features=features/np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)
    for row in rows:
        start=row.pop('start');similarities=features[start+1:start+17]@features[start]
        row.update(source_render_similarities=similarities.tolist(),heading=opposing_scores(similarities,row['source_azimuth_deg']),
                   maximum_source_similarity=float(similarities.max()),visually_reviewed=False)
    result=dict(method='official_pose_constrained_DINOv2_source_to_render_comparison',
        authorization='batch machine checks; no Qwen/vLLM or per-asset model image inspection',
        elapsed_seconds=time.monotonic()-started,objects=rows,held=held,identity=identity,
        feature_cache=dict(path=str(cache),sha256=sha(cache)) if cache.exists() else None,
        execution=dict(**execution, cuda_initialized=torch.cuda.is_initialized()),
        production_decisions_written=False,calibration_required=True)
    if args.calibration_reviews:
        reviews={r['item_index']:r for r in read(args.calibration_reviews)}
        pairs=[dict(item_index=r['item_index'],known_front=reviews[r['item_index']]['front'],
            predicted_front=r['heading']['front'],margin=r['heading']['margin'],max_similarity=r['maximum_source_similarity'],
            aspect_distortion=r['aspect_distortion_to_gt'],known_decision=reviews[r['item_index']]['decision'])
            for r in rows if reviews.get(r['item_index'],{}).get('front') in ['A','B']]
        result['calibration']=dict(evidence=dict(path=str(args.calibration_reviews),sha256=sha(args.calibration_reviews)),
            comparisons=pairs,correct=sum(p['known_front']==p['predicted_front'] for p in pairs),total=len(pairs),
            scope='Small current-cohort check only; not a measured population error rate')
    (args.output/'scores.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(scored=len(rows),held=len(held),calibration=result.get('calibration'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--research-report',type=Path,required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--calibration-reviews',type=Path)
    p.add_argument('--camera-metadata',type=Path,help='Official camera sidecar; leaves frozen generation inputs unchanged')
    run(p.parse_args())
