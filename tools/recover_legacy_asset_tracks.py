"""Rank old asset identities using several real frames; never auto-bind assets.

Retains every unresolved library record, including categories without a direct
nuScenes annotation mapping. Geometry proposals still require image review.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from prepare_asset_supplement_review import project, iou, rot


def read(p):
    return json.loads(Path(p).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--review', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'scenes').mkdir(exist_ok=True)
    old = read(a.review/'unresolved_all_categories.json')
    catalogue_path = Path('/mnt/ojc/workplace1/asset_library/manifests/asset_library_rigid.json')
    catalogue = {r['uid']: r for r in read(catalogue_path)['assets']}
    signature=hashlib.sha256(Path(__file__).read_bytes()+(a.review/'unresolved_all_categories.json').read_bytes()+catalogue_path.read_bytes()).hexdigest()
    jobs = {r['scene']: r for name in ['queue_manifest.json','followup_manifest.json'] for r in read(a.run/name)['jobs']}
    grouped = defaultdict(list)
    for r in old:
        grouped[r['scene']].append(r)
    result = []
    vehicles = {'car','truck','van','bus','vehicle','suv','sedan','trailer','pickup'}
    obstacles = {'cone':'movable_object.trafficcone','barrier':'movable_object.barrier'}
    for scene, assets in sorted(grouped.items()):
        shard=a.output/'scenes'/f'{scene}.json'
        if shard.exists():
            prior=read(shard)
            if prior['signature']!=signature:
                raise ValueError('Legacy track shard source or implementation changed; use a new output directory')
            result.extend(prior['records'])
            print(scene,len(assets),'cached',flush=True)
            continue
        start=len(result)
        meta = Path(read(jobs[scene]['prepared'])['data'])/'v1.0-trainval'
        samples = {r['token']:r for r in read(meta/'sample.json')}
        exposures = {Path(r['filename']).name:r for r in read(meta/'sample_data.json')}
        calibrations = {r['token']:r for r in read(meta/'calibrated_sensor.json')}
        poses = {r['token']:r for r in read(meta/'ego_pose.json')}
        cats = {r['token']:r['name'] for r in read(meta/'category.json')}
        instances = {r['token']:cats[r['category_token']] for r in read(meta/'instance.json')}
        tracks = defaultdict(list)
        for ann in read(meta/'sample_annotation.json'):
            tracks[ann['instance_token']].append((samples[ann['sample_token']]['timestamp'], ann))
        for tr in tracks.values():
            tr.sort(key=lambda x:x[0])
        for asset in assets:
            source = catalogue[asset['asset_id']].get('provenance',{}).get('source',{})
            out = dict(asset_id=asset['asset_id'],scene=scene,category=asset['category'],
                asset_path=asset['asset_path'],payload_present=Path(asset['asset_path']).is_file(),
                source_payload_sha256=asset['source_revision'],identity_verified=False,frames=[],candidates=[])
            result.append(out)
            if asset['category'] not in vehicles | obstacles.keys():
                out.update(status='retained_without_automatic_category_mapping',source=source,
                    next_action='Inspect source and reconstruction ownership before reuse; do not discard or regenerate.')
                continue
            frame_rows = [source]+source.get('frame_records',[])
            unique = {}
            for fr in frame_rows:
                if fr.get('source_image') and fr.get('bbox_xyxy'):
                    unique.setdefault(Path(fr['source_image']).name,fr)
            ordered = sorted(unique.values(), key=lambda x:Path(x['source_image']).name)
            chosen = [source] if source.get('source_image') and source.get('bbox_xyxy') else []
            chosen += [ordered[i] for i in sorted(set(np.linspace(0,len(ordered)-1,min(3,len(ordered)),dtype=int)))] if ordered else []
            selected = {Path(fr['source_image']).name:fr for fr in chosen}
            compatible = [token for token,cat in instances.items() if (cat.startswith('vehicle.') if asset['category'] in vehicles else cat==obstacles[asset['category']])]
            for filename, fr in selected.items():
                sd = exposures.get(filename)
                if not sd:
                    continue
                frame = dict(source_image=fr['source_image'],bbox_xyxy=fr['bbox_xyxy'],sample_data_token=sd['token'],
                    timestamp_us=sd['timestamp'],projections=[])
                out['frames'].append(frame)
                for token in compatible:
                    tr = tracks[token]; times = np.array([t for t,_ in tr],dtype=np.int64); t=sd['timestamp']
                    if t<times[0] or t>times[-1]:
                        continue
                    upper = int(np.searchsorted(times,t)); lower=max(0,upper-1)
                    if times[upper]==t:
                        lower=upper
                    ann=dict(tr[lower][1]); gap=int(times[upper]-times[lower])
                    if gap>1000000:
                        continue
                    if gap:
                        f=(t-times[lower])/gap; other=tr[upper][1]
                        ann['translation']=((1-f)*np.array(ann['translation'])+f*np.array(other['translation'])).tolist()
                        ann['size']=((1-f)*np.array(ann['size'])+f*np.array(other['size'])).tolist()
                        q=Slerp([0.,1.],Rotation.from_matrix([rot(ann['rotation']),rot(other['rotation'])]))([f]).as_quat()[0]
                        ann['rotation']=q[[3,0,1,2]].tolist()
                    box=project(ann,calibrations[sd['calibrated_sensor_token']],poses[sd['ego_pose_token']],sd['width'],sd['height'])
                    overlap=iou(fr['bbox_xyxy'],box) if box else 0.
                    if overlap>=.05:
                        frame['projections'].append(dict(instance_token=token,category=instances[token],bbox_xyxy=box,iou=overlap,
                            annotation_bracket=[tr[lower][1]['token'],tr[upper][1]['token']],interpolation_fraction=0. if not gap else f))
                frame['projections'].sort(key=lambda x:-x['iou'])
            tokens={p['instance_token'] for fr in out['frames'] for p in fr['projections']}
            for token in tokens:
                scores=[next((p['iou'] for p in fr['projections'] if p['instance_token']==token),0.) for fr in out['frames']]
                out['candidates'].append(dict(instance_token=token,category=instances[token],mean_iou=float(np.mean(scores)),
                    supported_frames=sum(s>=.3 for s in scores),frame_ious=scores))
            out['candidates'].sort(key=lambda x:(-x['mean_iou'],x['instance_token']))
            out['candidates']=out['candidates'][:3]
            out['status']='multiframe_proposal_requires_visual_review' if out['candidates'] else 'retained_no_supported_projection'
            out['next_action']='Review source crops against projected instances; preserve unresolved records and hold plausible duplicates.'
        temp=shard.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(signature=signature,records=result[start:]),ensure_ascii=False,indent=2)+'\n')
        temp.replace(shard)
        print(scene,len(assets),flush=True)
    assert len(result)==len(old) and len({r['asset_id'] for r in result})==len(result)
    (a.output/'records.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    summary=dict(total_records=len(result),status_counts=dict(Counter(r['status'] for r in result)),
        multiframe_records=sum(len(r['frames'])>=2 for r in result),
        verified_bindings=0,library_modified=False,
        input_sha256=hashlib.sha256((a.review/'unresolved_all_categories.json').read_bytes()).hexdigest(),
        catalogue_sha256=hashlib.sha256(catalogue_path.read_bytes()).hexdigest(),
        method='Actual exposure extrinsics and interpolated official poses; no trajectory extrapolation; geometry is only review evidence.')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
