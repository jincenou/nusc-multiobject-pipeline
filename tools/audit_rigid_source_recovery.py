"""Recover hash-bound historical evidence, preserving later package exclusions."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory',type=Path,required=True)
    parser.add_argument('--reconstruction',type=Path,required=True)
    parser.add_argument('--asset-work',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    groups=defaultdict(list)
    for asset in json.loads(a.inventory.read_text())['assets']:
        if asset['kind']=='rigid' and asset['identity_verified']:groups[asset['scene']].append(asset)
    results=[]
    for scene,assets in sorted(groups.items()):
        prepared=a.reconstruction/'scenes'/scene/'prepared.json'
        if not prepared.exists():
            continue
        prep=json.loads(prepared.read_text());tables=Path(prep['data'])/'v1.0-trainval';raw=Path(prep['raw'])
        sensors={x['token']:x['channel'] for x in json.loads((tables/'sensor.json').read_text())}
        channels={x['token']:sensors[x['sensor_token']] for x in json.loads((tables/'calibrated_sensor.json').read_text())}
        exposures={str((raw/x['filename']).resolve()):x for x in json.loads((tables/'sample_data.json').read_text())}
        exports={}
        for asset in assets:
            package=Path(asset['asset_path']).parent;manifest=package/'asset.json';p=json.loads(manifest.read_text())['provenance']
            source=p['source'];original=a.asset_work/p['batch_id']/'runs'/('nuscenes_'+scene)/'scenes'/scene/'logs/export_items_full.json'
            record=dict(asset_id=asset['asset_id'],instance_token=asset['instance_token'],scene=scene,
                package=str(manifest),package_sha256=sha(manifest),package_reference_selection=p.get('real_view_selection'),
                recovered=[],errors=[],quality_approved=False,auto_admit=False)
            try:
                if str(original) not in exports:exports[str(original)]=(json.loads(original.read_text()),sha(original))
                items,export_sha=exports[str(original)];record.update(export=str(original),export_sha256=export_sha)
                matches=[x for x in items if x['asset_id']==source['candidate_id'] and x['scene_id']==scene
                         and x['source']['camera_name']==source['camera_name']
                         and x['source'].get('timestamp_us')==source.get('timestamp_us')]
                if len(matches)!=1:raise ValueError('No unique candidate/camera/exposure match')
                anchor=exposures[str(Path(matches[0]['source']['source_image']).resolve())]
                if anchor['timestamp']!=source['timestamp_us']:raise ValueError('Anchor exposure mismatch')
                local_anchor=package/source['source_image']
                if not local_anchor.is_file() or sha(local_anchor)!=sha(raw/anchor['filename']):
                    raise ValueError('Anchor source JPEG bytes mismatch')
                seen=set()
                for ref in matches[0].get('real_images',[]):
                    if not ref.get('real_view_eligible'):continue
                    try:
                        image=Path(ref['source_image']).resolve();exposure=exposures[str(image)]
                        if channels[exposure['calibrated_sensor_token']]!='CAM_'+ref['camera_name'].upper():raise ValueError('Reference camera mismatch')
                        if exposure['token'] in seen:raise ValueError('Duplicate exposure')
                        rgba=Path(ref['rgba_path']);digest=sha(rgba)
                        if digest!=ref['sha256']:raise ValueError('Reference alpha changed')
                        box=ref['crop_box']
                        with Image.open(rgba) as mask:
                            if mask.mode!='RGBA' or mask.size!=(box[2]-box[0],box[3]-box[1]):raise ValueError('Mask not native RGBA crop')
                            bounds=mask.getchannel('A').getbbox()
                            if bounds is None:raise ValueError('Empty alpha')
                        seen.add(exposure['token'])
                        record['recovered'].append(dict(sample_data_token=exposure['token'],timestamp_us=exposure['timestamp'],
                            camera=channels[exposure['calibrated_sensor_token']],source=str(image),source_sha256=sha(image),
                            rgba=str(rgba),rgba_sha256=digest,crop_box=box,foreground_wh=[bounds[2]-bounds[0],bounds[3]-bounds[1]],
                            review_status='requires_current_occlusion_identity_and_geometry_review',occlusion='unreviewed'))
                    except (OSError,KeyError,ValueError) as error:record['errors'].append(str(error))
            except (OSError,KeyError,ValueError) as error:record['errors'].append(str(error))
            results.append(record)
        report=dict(scene=scene,assets=[r for r in results if r['scene']==scene],quality_approved=False)
        (a.output/(scene+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    summary=dict(assets_checked=len(results),assets_with_two_recovered_views=sum(len(r['recovered'])>=2 for r in results),
        previously_no_package_references_with_two_recovered=sum(not r['package_reference_selection'].get('real_count') and len(r['recovered'])>=2 for r in results),
        source_views=sum(len(r['recovered']) for r in results),errors=dict(Counter(e for r in results for e in r['errors'])),
        quality_approved=False,auto_admitted=0,note='Recovered historical masks do not override later package reference rejections.')
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
