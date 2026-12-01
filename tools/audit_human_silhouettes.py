"""Triage human geometry using retained, time-bound source segmentation.

Interpolated video masks are approximate evidence, not independent ground truth.
Native target blur is never scored by this tool.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import numpy as np
    from PIL import Image
    from scipy.ndimage import label
    started=time.time();results=[];unavailable=[];seen=set()
    for job_path in sorted((a.run_root/'jobs').glob('*.json')):
        job=json.loads(job_path.read_text());asset=job['asset']
        if asset['kind']!='human':continue
        records=sorted(Path(job['output']).glob('groups/*/record.json'))
        if not records:continue
        package=Path(asset['manifest']).parent
        try:
            manifest=json.loads(Path(asset['manifest']).read_text())
            native=json.loads((package/'refs/native.json').read_text())
            mapping=json.loads((package/'refs/frame_mapping.json').read_text())['frames']
            frames={r['sample_data_token']:r for r in native['frames']}
            source=Path(native['frames'][0]['path']).parent.parent/'segmentation'
            source_manifest=json.loads((source/'manifest.json').read_text())
            mask_file=source/'target_masks.npz';digest=hashlib.sha256(mask_file.read_bytes()).hexdigest()
            if digest!=source_manifest['mask_sha256']:raise ValueError('Segmentation hash mismatch')
            with np.load(mask_file) as data:masks=data['masks'].astype(np.float32)
            if len(masks)!=len(mapping):raise ValueError('Mask sequence and action clock disagree')
            if masks.max()<=1:masks*=255
            primary=manifest['provenance']['selection']['camera']
            times=np.asarray([r['source_relative_exposure_seconds'] for r in mapping]);slots=np.asarray([r['slot'] for r in mapping])
            origin=native['frames'][0]['frame_timestamp_micros']
            if np.any(np.diff(times)<=0):raise ValueError('Invalid source action clock')
        except (OSError,KeyError,ValueError) as error:
            unavailable.append(dict(asset_id=asset['asset_id'],reason=str(error)));continue
        for record_path in records:
            group=record_path.parent
            plan=json.loads((group/'plan.json').read_text())
            row=next(r for r in plan['rows'] if r['camera']==primary)
            key=asset['instance_token']+':'+row['sample_data_token']
            # An asynchronous bundle may reuse a physical camera exposure.
            # Check every record, retaining exact provenance for every bundle;
            # only the summary exposure count is deduplicated.
            reference=frames.get(row['sample_data_token'])
            if reference is None:
                unavailable.append(dict(asset_id=asset['asset_id'],exposure=row['sample_data_token'],reason='No exact native source frame'));continue
            relative=(row['timestamp_us']-origin)/1e6
            if not times[0]<=relative<=times[-1]:raise ValueError('Evaluated outside learned action clock')
            frame=float(np.interp(relative,times,slots))
            if abs(frame-row['asset_frame'])>1e-6:raise ValueError('Rendered action time mismatches source clock')
            if hashlib.sha256(Path(row['source']).read_bytes()).hexdigest()!=reference['raw_source_sha256']:
                raise ValueError('Bound raw source image changed')
            lo=int(np.floor(frame));hi=min(lo+1,len(masks)-1);fraction=frame-lo
            size=(row['width'],row['height'])
            def project(index):
                matrix=np.asarray(mapping[index]['undistorted_to_input'])
                np.testing.assert_allclose(matrix[2],[0,0,1],atol=1e-8)
                mask=Image.fromarray(np.uint8(np.clip(masks[index],0,255)))
                return np.asarray(mask.transform(size,Image.Transform.AFFINE,tuple(matrix[:2].reshape(-1)),resample=Image.Resampling.BILINEAR),dtype=np.float32)/255
            # Each video frame has its own moving crop: map both into the raw
            # image before interpolation, rather than assuming a fixed crop.
            target=(1-fraction)*project(lo)+fraction*project(hi)
            with Image.open(group/'rendered'/f'{primary}_alpha.png') as image:alpha=np.asarray(image,dtype=np.float32)/255
            predicted=alpha>.2;reference_mask=target>.5
            union=(predicted|reference_mask).sum();intersection=(predicted&reference_mask).sum()
            components,count=label(predicted)
            sizes=np.bincount(components.reshape(-1))[1:]
            detached=int(sizes.sum()-sizes.max()) if len(sizes) else 0
            result=dict(asset_id=asset['asset_id'],scene=asset['scene'],record=str(record_path),camera=primary,
                sample_data_token=row['sample_data_token'],timestamp_us=row['timestamp_us'],asset_frame=frame,
                candidate_alpha_sha256=hashlib.sha256((group/'rendered'/f'{primary}_alpha.png').read_bytes()).hexdigest(),
                render_audit_sha256=hashlib.sha256((group/'rendered/audit.json').read_bytes()).hexdigest(),
                plan_sha256=hashlib.sha256((group/'plan.json').read_bytes()).hexdigest(),
                silhouette_iou=float(intersection/union) if union else None,
                predicted_pixels=int(predicted.sum()),reference_pixels=int(reference_mask.sum()),
                detached_predicted_pixels=detached,detached_fraction=float(detached/max(1,predicted.sum())),
                source_mask_sha256=digest,source_mask=str(mask_file),
                mask_evidence='Retained SAM2 video segmentation; adjacent masks mapped to raw coordinates and interpolated at actual exposure',
                needs_visual_review=bool(not union or intersection/union<.65 or detached/max(1,predicted.sum())>.02))
            results.append(result)
            seen.add(key)
        print(json.dumps(dict(asset=asset['asset_id'],checked=len(results))),flush=True)
    report=dict(started=started,finished=time.time(),checked_primary_exposures=len(seen),checked_group_views=len(results),
        assets=len({r['asset_id'] for r in results}),flagged_exposures=len({(r['asset_id'],r['sample_data_token']) for r in results if r['needs_visual_review']}),
        target_blur_scored=False,training_quality_certified=False,
        limitation='Source video segmentation is approximate and may omit accessories or reflect interpolation errors; flags prioritize visual review, not automatic rejection.',
        unavailable=unavailable,results=results)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['results','unavailable']},indent=2))


if __name__=='__main__':main()
