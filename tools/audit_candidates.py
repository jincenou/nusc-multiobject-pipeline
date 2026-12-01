"""Independently audit a completed-record snapshot against raw nuScenes metadata.

This verifies file/capture/GT contracts, not visual removal or pose quality.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation
    import torch
    from nuscenes.utils.splits import create_splits_scenes
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from capture_groups import CAMERAS
    torch.set_num_threads(2)
    started=time.time()
    records=sorted(a.run_root.glob('assets/*/groups/*/record.json'))
    if a.limit:records=records[:a.limit]
    scenes={json.loads(p.read_text())['scene'] for p in records}
    official={}
    for scene in sorted(scenes):
        cache=torch.load(a.run_root/'captures'/(scene+'.captures.pt'),map_location='cpu',weights_only=False)
        first=Path(cache['images'][0])
        row=next(r for r in cache['rows'].values() if Path(r['filename']).name==first.name)
        if not str(first).endswith(row['filename']):raise ValueError('Cannot locate original raw tables')
        raw=Path(str(first)[:-len(row['filename'])])
        tables={name:{r['token']:r for r in json.loads((raw/'v1.0-trainval'/(name+'.json')).read_text())}
                for name in ['sample_data','sample','scene','calibrated_sensor','sensor','ego_pose','instance']}
        official[scene]=dict(raw=raw,tables=tables,train_from_world=np.asarray(cache['result']['train_from_world']))
        del cache
    splits=create_splits_scenes()
    hashes={};pixels={}

    def hashed(path):
        stat=path.stat();key=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
        if key not in hashes:
            h=hashlib.sha256()
            with path.open('rb') as file:
                for chunk in iter(lambda:file.read(4*1024*1024),b''):h.update(chunk)
            hashes[key]=h.hexdigest()
        return hashes[key]

    def pixel_hash(path,size):
        stat=path.stat();key=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,tuple(size))
        if key not in pixels:
            with Image.open(path) as image:
                if image.width<size[0] or image.height<size[1]:raise ValueError('Image smaller than declared camera crop')
                pixels[key]=hashlib.sha256(image.convert('RGB').crop((0,0,*size)).tobytes()).hexdigest()
        return pixels[key]

    def pose(row):
        matrix=np.eye(4)
        matrix[:3,:3]=Rotation.from_quat(np.asarray(row['rotation'])[[1,2,3,0]]).as_matrix()
        matrix[:3,3]=row['translation']
        return matrix

    def check(path):
        errors=[]
        record=json.loads(path.read_text());group=path.parent
        plan=json.loads((group/'plan.json').read_text())
        audit=json.loads((group/'rendered/audit.json').read_text())
        scene=record['scene'];source=official[scene];tables=source['tables']
        keys=[];view_evidence=[]
        def require(condition,message):
            if not condition:raise ValueError(message)
        try:
            require(record['split'] in ['train','val'] and scene in splits[record['split']],'Incorrect official scene split')
            require(record['instance_tokens']==[plan['instance_token']],'Instance combination mismatch')
            require(plan['instance_token'] in tables['instance'],'Instance missing in official tables')
            require(len(plan['rows'])==6 and {r['camera'] for r in plan['rows']}==set(CAMERAS),'Incomplete/distorted six-camera set')
            require(len(audit['views'])==6 and {r['camera'] for r in audit['views']}==set(CAMERAS),'Incomplete view audit')
            require(hashed(group/'plan.json')==audit['plan_sha256'],'Plan changed after rendering')
            require(audit['training_quality_certified'] is False and record['training_quality_certified'] is False,'Unreviewed candidate marked certified')
            for row in plan['rows']:
                native=tables['sample_data'][row['sample_data_token']]
                calibration=tables['calibrated_sensor'][native['calibrated_sensor_token']]
                sensor=tables['sensor'][calibration['sensor_token']]
                sample=tables['sample'][native['sample_token']]
                require(tables['scene'][sample['scene_token']]['name']==scene,'Cross-scene exposure')
                require(sensor['channel']==row['camera'],'Wrong physical camera')
                require(native['timestamp']==row['timestamp_us'],'Wrong physical exposure time')
                raw_image=source['raw']/native['filename']
                require(Path(row['source']).resolve()==raw_image.resolve(),'GT image not the official sample_data source')
                np.testing.assert_allclose(np.asarray(row['K'])[0],calibration['camera_intrinsic'],rtol=0,atol=1e-3)
                world_camera=pose(tables['ego_pose'][native['ego_pose_token']])@pose(calibration)
                expected=source['train_from_world']@world_camera@np.diag([1,-1,-1,1])
                actual=np.asarray(row['model_camera_to_world'])[0]
                np.testing.assert_allclose(actual,expected[:3],rtol=0,atol=2e-3)
                v=next(v for v in audit['views'] if v['camera']==row['camera'])
                require(v['sample_data_token']==row['sample_data_token'] and v['timestamp_us']==row['timestamp_us'],'Rendered exposure audit mismatch')
                require(v['restoration_max_error']==0,'Native target restoration failure')
                require(set(v['files'])=={'input','target','gt','removed','alpha','native_actor_alpha'},'Incomplete evidence file set')
                size=(row['width'],row['height'])
                for suffix,entry in v['files'].items():
                    file=group/'rendered'/entry['path']
                    require(file.parent.resolve()==(group/'rendered').resolve(),'Unexpected external artifact path')
                    require(hashed(file)==entry['sha256'],'File hash mismatch: '+str(file))
                    with Image.open(file) as im:require(im.size==size,'Rendered image shape mismatch')
                gt=group/'rendered'/v['files']['gt']['path']
                require(pixel_hash(gt,size)==pixel_hash(raw_image,size),'GT pixels differ from raw image and native crop')
                key=f"{scene}:{native['token']}:{plan['instance_token']}"
                keys.append(key)
                view_evidence.append(dict(key=key,hashes={k:v['files'][k]['sha256'] for k in ['input','target','gt']}))
            require(keys==record['sample_keys'],'Sample keys do not match physical identity')
            stamps=[r['timestamp_us'] for r in plan['rows']]
            require(max(stamps)-min(stamps)<=60000,'Exposure bundle exceeds declared span')
        except Exception as error:
            errors.append(f'{type(error).__name__}: {error}')
        return dict(record=str(path),asset_id=record['asset_id'],scene=scene,keys=keys,
                    views=view_evidence,errors=errors,contract_passed=not errors)

    results=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for item in pool.map(check,records):
            results.append(item)
            if len(results)%100==0:print(json.dumps(dict(checked=len(results),failed=sum(not r['contract_passed'] for r in results))),flush=True)
    seen={};duplicate_errors=[]
    for result in results:
        for view in result['views']:
            if view['key'] in seen and seen[view['key']]!=view['hashes']:
                duplicate_errors.append(view['key'])
            seen[view['key']]=view['hashes']
    report=dict(snapshot_started=started,finished=time.time(),seconds=time.time()-started,
        source_run=str(a.run_root.resolve()),groups=len(results),contract_passed_groups=sum(r['contract_passed'] for r in results),
        unique_exposure_pairs=len(seen),unique_triplet_images=3*len(seen),
        conflicting_duplicate_exposures=sorted(set(duplicate_errors)),
        assets=len({r['asset_id'] for r in results}),scenes=len(scenes),
        training_quality_certified=False,
        verified=['actual file hashes','six physical cameras','official timestamps and calibration',
                  'camera pose against raw ego/sensor transforms','GT pixels against raw source crop',
                  'official scene splits','exposure/instance keys','duplicate pixel consistency'],
        not_verified=['visual identity and pose fidelity','complete original-object removal',
                      'occlusion and contact shadows','all target pixels against independent native re-render'],
        failures=[r for r in results if not r['contract_passed']],results=results)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=a.output.with_suffix('.tmp');temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(a.output)
    print(json.dumps({k:v for k,v in report.items() if k not in ['results','failures']},indent=2),flush=True)
    if report['failures'] or duplicate_errors:raise SystemExit(1)


if __name__=='__main__':main()
