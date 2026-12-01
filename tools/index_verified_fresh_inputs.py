"""Validate and index existing fresh generation inputs without launching models."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha
from tools.real_instance_identity import canonical_instance


def build(fresh,output):
    assert not output.exists(),'Preserve existing verified input index'
    output.mkdir(parents=True)
    files={};rows=[];tokens=set();batch_rows=[]
    def verify(path,expected=None,image=False):
        path=Path(path).resolve();key=str(path)
        if key not in files:
            before=path.stat();digest=sha(path);after=path.stat()
            assert (before.st_ino,before.st_size,before.st_mtime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns)
            record=dict(path=key,sha256=digest,bytes=after.st_size)
            if image:
                with Image.open(path) as im:
                    record.update(width=im.width,height=im.height,mode=im.mode);im.verify()
            files[key]=record
        if expected is not None:assert files[key]['sha256']==expected,'Input hash changed: '+key
        return files[key]
    for batch in sorted((fresh/'generation_batches').glob('batch*')):
        routes_path=batch/'asset_routes.json'
        if not routes_path.exists():continue
        routes=read(routes_path);handoff_path=batch/'flux_input.json';handoff=read(handoff_path)
        route_ref=verify(routes_path);handoff_ref=verify(handoff_path,routes['flux_input_sha256'])
        indexed={r['obj_id']:r for r in handoff}
        assert len(indexed)==len(handoff)==len(routes['assets'])
        assert set(indexed)=={r['obj_id'] for r in routes['assets']}
        cohort=routes['generation_cohort'];verify(cohort['path'],cohort['sha256'])
        batch_rows.append(dict(batch=str(batch),objects=len(handoff),routes=route_ref,flux_input=handoff_ref))
        for route in routes['assets']:
            source=route['source'];token=canonical_instance(source['instance_token'])
            assert token not in tokens,'Duplicate physical identity across generation inputs';tokens.add(token)
            item=indexed[route['obj_id']];assert item['scene_id']==route['scene_id']==source['scene_id']
            gt=verify(source['source_image'],source['source_sha256'],True)
            assert (gt['width'],gt['height'])==(1600,900)
            images=[]
            for image in route['real_images']+[route['source_mask_reference']]:
                images.append(dict(rgba=verify(image['rgba_path'],image['sha256'],True),
                    raw_gt=verify(image['source_image'],image['source_sha256'],True),
                    sample_data_token=image['sample_data_token'],timestamp_us=image['timestamp_us']))
            white=verify(item['image_path'],image=True)
            assert white['mode']=='RGB' and white['width']>0 and white['height']>0
            rows.append(dict(physical_instance_token=token,official_instance_token=source['instance_token'],
                scene=route['scene_id'],obj_id=route['obj_id'],category=route['category'],existing_batch=str(batch),
                asset_routes=route_ref,flux_input=handoff_ref,input_image=white,source_gt=gt,source_images=images,
                generation_cohort=cohort,flux_item=item,route=route))
    assert len(rows)==1077,'The expected ready source partition changed; reconcile it before asserting completeness'
    rows.sort(key=lambda r:r['physical_instance_token'])
    with (output/'ready_inputs.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    write(output/'files.json',dict(files=list(files.values())))
    summary=dict(created=time.time(),state='all_existing_fresh_inputs_verified',physical_objects=len(rows),batches=len(batch_rows),
        verified_unique_files=len(files),verified_image_files=sum('width' in r for r in files.values()),
        existing_bytes_verified=sum(r['bytes'] for r in files.values()),copied_image_bytes=0,
        duplicate_physical_identities=0,all_declared_hashes_match=True,all_images_decode=True,
        ready_inputs=dict(path=str(output/'ready_inputs.jsonl'),sha256=sha(output/'ready_inputs.jsonl')),
        files=dict(path=str(output/'files.json'),sha256=sha(output/'files.json')),batch_routes=batch_rows,
        new_generation_started=False,new_per_object_visual_inspection=False,
        execution_rule='Index only: continue existing batch controllers under the same fresh-cohort identity registry; do not submit these objects as another generation batch.')
    write(output/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='batch_routes'},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fresh',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.fresh.resolve(),a.output.resolve())
