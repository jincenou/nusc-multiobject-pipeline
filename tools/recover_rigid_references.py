"""Recover source-bound rigid alpha evidence without modifying asset packages.

Recovered references are candidates for geometry/occlusion review, not a reversal
of package-level reference selection or automatic admission to pair production.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from PIL import Image

from prepare_reconstruction import write


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recover(prepared, production, output):
    prepared_record=json.loads(prepared.read_text())
    scene=prepared_record['scene']
    tables=Path(prepared_record['data'])/'v1.0-trainval'
    raw=Path(prepared_record['raw'])
    samples={x['token']:x for x in json.loads((tables/'sample.json').read_text())}
    sensors={x['token']:x['channel'] for x in json.loads((tables/'sensor.json').read_text())}
    channels={x['token']:sensors[x['sensor_token']] for x in json.loads((tables/'calibrated_sensor.json').read_text())}
    exposures={str((raw/x['filename']).resolve()):x for x in json.loads((tables/'sample_data.json').read_text())}
    exported=production/'runs'/('nuscenes_'+scene)/'scenes'/scene/'logs/export_items_full.json'
    items=json.loads(exported.read_text())
    by_id={}
    for row in items:by_id.setdefault(row['asset_id'],[]).append(row)
    export_sha=digest(exported)
    results=[]
    for asset in prepared_record['assets']:
        if asset['kind']!='rigid':continue
        directory=Path(asset['asset_path']).parent
        package_path=directory/'asset.json';package=json.loads(package_path.read_text())
        source=package['provenance']['source'];candidate=source['candidate_id']
        matching=[r for r in by_id.get(candidate,[]) if r['scene_id']==scene
                  and r['source']['camera_name']==source['camera_name']
                  and Path(r['source']['source_image']).resolve()==Path(source['source_image']).resolve()]
        result=dict(asset_id=asset['asset_id'],instance_token=asset['instance_token'],scene=scene,
                    asset_manifest=str(package_path),asset_manifest_sha256=digest(package_path),
                    exported_records=str(exported),exported_records_sha256=export_sha,
                    views=[],errors=[],quality_approved=False,
                    package_reference_selection=package['provenance'].get('real_view_selection'))
        if len(matching)!=1:
            result['errors'].append('No unique source-camera/exposure/candidate match')
        else:
            seen=set()
            for reference in matching[0].get('real_images',[]):
                if not reference.get('real_view_eligible',False):continue
                try:
                    path=Path(reference['source_image']).resolve();row=exposures[str(path)]
                    if channels[row['calibrated_sensor_token']]!='CAM_'+reference['camera_name'].upper():
                        raise ValueError('Camera mismatch')
                    if row['sample_token'] not in samples:raise ValueError('Source not in prepared scene')
                    rgba=Path(reference['rgba_path'])
                    if digest(rgba)!=reference['sha256']:raise ValueError('Mask bytes differ from export receipt')
                    box=reference['crop_box']
                    with Image.open(rgba) as image:
                        if image.mode!='RGBA':raise ValueError('Reference has no explicit alpha')
                        w,h=image.size
                        if (w,h)!=(box[2]-box[0],box[3]-box[1]):raise ValueError('Mask is not a native-size source crop')
                        if image.getchannel('A').getbbox() is None:raise ValueError('Empty alpha')
                    if row['token'] in seen:raise ValueError('Repeated physical source exposure')
                    seen.add(row['token'])
                    result['views'].append(dict(sample_data_token=row['token'],timestamp_us=row['timestamp'],
                        camera=channels[row['calibrated_sensor_token']],source=str(path),source_sha256=digest(path),
                        rgba=str(rgba),rgba_sha256=reference['sha256'],crop_box=box,
                        occlusion='unreviewed',observation_method=reference.get('observation_method','anchor_segmentation'),
                        inherited_reference_eligible=True,review_status='pending_geometry_and_occlusion'))
                except (OSError,KeyError,ValueError) as error:
                    result['errors'].append(str(error))
        results.append(result)
    report=dict(scene=scene,prepared_sha256=digest(prepared),assets=results,
        summary=dict(assets=len(results),with_two_or_more_bound_views=sum(len(r['views'])>=2 for r in results),
                     bound_views=sum(len(r['views']) for r in results),errors=dict(Counter(e for r in results for e in r['errors']))),
        quality_approved=False,contract='Native alpha evidence only; recovered references still require geometry/occlusion review; RGB must not be pasted into input')
    write(output,report)
    return report['summary']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--production',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(recover(a.prepared,a.production,a.output)))
