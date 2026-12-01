"""Segment explicitly reviewed same-instance sources with existing SAM2 weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import math
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import segmentation_key, valid_segment, read, write, reserve


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=8)
def automatic_source_evidence(path,expected_hash):
    if sha(path)!=expected_hash:raise ValueError('Automatic source evidence changed')
    return {r['physical_instance_token']:r for r in read(path)['objects']}


def validate_source_admission(row):
    if row['source_review_status']=='accepted_for_segmentation_pilot':return
    if (row['source_review_status']!='automatic_GT_source_candidate_pending_mask'
            or row.get('source_admission_mode')!='automatic_GT_visibility_geometry_and_native_pixels'):
        raise ValueError('Source has no supported admission evidence')
    token=row['physical_instance_token'];view=row['selected_view']
    proofs=row.get('source_review_evidence',[])
    if not proofs:raise ValueError('Automatic source admission requires hashed evidence')
    for proof in proofs:
        decision=automatic_source_evidence(proof['path'],proof['sha256']).get(token)
        if not decision or decision['state']!='automatic_source_candidate_pending_mask':continue
        chosen=decision['chosen'];original=chosen['view']
        if chosen['scene']!=row['scene'] or chosen['instance_token']!=row['instance_token']:
            raise ValueError('Automatic source identity mismatch')
        for field in ['sample_data_token','annotation_token','source','source_sha256','bbox_xyxy','timestamp_us']:
            if original[field]!=view[field]:raise ValueError('Automatic source view changed: '+field)
        if any(v['sample_data_token']!=view['sample_data_token'] for v in row['source_views']):
            raise ValueError('Automatic admission covers only its selected view')
        if sha(view['source'])!=view['source_sha256']:raise ValueError('Automatic source pixels changed')
        return
    raise ValueError('No matching automatic source decision')


def correction_controls(view, image_size):
    """Validate explicitly reviewed SAM points in native image coordinates."""
    prompt = view.get('sam_prompt') or {}
    post = view.get('mask_postprocess') or {}
    if set(prompt)-{'points','labels','box_xyxy'} or set(post)-{'largest_component'}:
        raise ValueError('Unknown mask correction control')
    if 'largest_component' in post and not isinstance(post['largest_component'], bool):
        raise ValueError('largest_component must be boolean')
    points, labels = prompt.get('points', []), prompt.get('labels', [])
    if (points or labels or 'points' in prompt or 'labels' in prompt) and (not points or len(points) != len(labels)):
        raise ValueError('SAM correction needs paired points and labels')
    width, height = image_size
    for point, label in zip(points, labels):
        if len(point) != 2 or label not in (0, 1) or any(not math.isfinite(float(x)) for x in point):
            raise ValueError('Invalid SAM correction point or label')
        if not (0 <= point[0] < width and 0 <= point[1] < height):
            raise ValueError('SAM correction point lies outside native source image')
    box = prompt.get('box_xyxy')
    if box is not None and (len(box)!=4 or any(not math.isfinite(float(x)) for x in box)
            or not (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height)):
        raise ValueError('SAM correction box lies outside native source image')
    return points, labels, post.get('largest_component', False), box


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda:0', choices=['cuda:0', 'cpu'])
    p.add_argument('--cache', type=Path, help='Shared content-addressed SAM cache across batches')
    a = p.parse_args()
    import numpy as np
    from PIL import Image, ImageDraw, ImageOps
    import torch
    torch.set_num_threads(4)
    sys.path.insert(0, '/mnt/ojc/third_party/Grounded-SAM-2')
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    checkpoint = Path('/mnt/ojc/third_party/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt')
    predictor = None
    model_revision = sha(checkpoint)
    records = json.loads(a.input.read_text())
    a.output.mkdir(parents=True, exist_ok=True)
    results = []
    previous = read(a.output/'segmentation.json').get('assets', []) if (a.output/'segmentation.json').exists() else []
    previous_views = {v['segmentation_key']:v for row in previous for v in row['views'] if v.get('segmentation_key')}
    for row in records:
        validate_source_admission(row)
        views = [row['selected_view']] + [x for x in row['source_views'] if x['sample_data_token'] != row['selected_view']['sample_data_token']]
        result = dict(review_id=row['review_id'],scene=row['scene'],instance_token=row['instance_token'],
            category=row['category'],native_actor_expected=row['native_actor_expected_from_current_parser'],
            source_review_note=row['source_review_note'],views=[])
        for index, view in enumerate(views):
            reserve(a.output)
            with Image.open(view['source']) as source:
                points, labels, largest_component, correction_box = correction_controls(view, source.size)
            key = segmentation_key(row, view, model_revision)
            cached = previous_views.get(key)
            receipt = a.cache/key[:2]/(key+'.json') if a.cache else None
            if cached is None and receipt and receipt.exists():
                cached = read(receipt)
            if cached and valid_segment(cached):
                result['views'].append(dict(cached, **{k:v for k,v in view.items() if k not in cached}))
                print(row['review_id'], index, 'reused verified segmentation', flush=True)
                continue
            if predictor is None:
                model = build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml', str(checkpoint), device=a.device)
                predictor = SAM2ImagePredictor(model)
            image = Image.open(view['source']).convert('RGB')
            rgb = np.array(image)
            with torch.inference_mode():
                predictor.set_image(rgb)
                prompt_args = dict(point_coords=np.asarray(points,dtype=np.float32),
                                   point_labels=np.asarray(labels,dtype=np.int32)) if points else {}
                masks,scores,_ = predictor.predict(box=np.asarray(correction_box or view['bbox_xyxy'],dtype=np.float32),
                                                  multimask_output=False, **prompt_args)
            mask=masks[0].astype(bool)
            if largest_component:
                from scipy.ndimage import label
                components, count = label(mask)
                if count:
                    sizes = np.bincount(components.ravel());sizes[0] = 0
                    mask = components == int(sizes.argmax())
            if mask.sum()<16:
                raise ValueError('Empty segmentation')
            ys,xs=np.where(mask)
            pad=16
            box=[max(0,int(xs.min())-pad),max(0,int(ys.min())-pad),min(image.width,int(xs.max())+pad+1),min(image.height,int(ys.max())+pad+1)]
            rgba=image.copy();rgba.putalpha(Image.fromarray(mask.astype(np.uint8)*255))
            rgba=rgba.crop(box)
            stem=f"{row['review_id']}_{index:02d}"
            rgba_path=a.output/(stem+'.png');rgba.save(rgba_path)
            # Preserve the native-resolution mask and its crop mapping. An RGBA
            # crop alone cannot be used as a full-frame source/removal mask.
            mask_path=a.output/(stem+'_mask.png')
            Image.fromarray(mask.astype(np.uint8)*255).save(mask_path)
            white=Image.new('RGB',rgba.size,'white');white.paste(rgba,mask=rgba.getchannel('A'))
            anchor=a.output/(stem+'_white.jpg');white.save(anchor,quality=97)
            compare=Image.new('RGB',(1000,480),'#333333')
            context=ImageOps.contain(image.crop(box),(490,450));foreground=ImageOps.contain(white,(490,450))
            compare.paste(context,((500-context.width)//2,25+(450-context.height)//2))
            compare.paste(foreground,(500+(500-foreground.width)//2,25+(450-foreground.height)//2))
            ImageDraw.Draw(compare).text((8,5),f"{stem} {row['scene']} {view['camera']} RAW / SAM2",fill='white')
            compare.save(a.output/(stem+'_review.jpg'),quality=92)
            segmented_view=dict(view,rgba_path=str(rgba_path.resolve()),sha256=sha(rgba_path),
                source_sha256=sha(view['source']),crop_box=box,anchor=str(anchor.resolve()),sam_score=float(scores[0]),
                mask_path=str(mask_path.resolve()),mask_sha256=sha(mask_path),mask_geometry=[image.height,image.width],
                foreground_pixels=int(mask.sum()),mask_review_status='pending_visual_review',
                anchor_sha256=sha(anchor),segmentation_key=key,model_revision=model_revision)
            result['views'].append(segmented_view)
            if receipt:
                write(receipt,segmented_view)
            print(stem,'segmented',int(mask.sum()),flush=True)
        results.append(result)
        write(a.output/'segmentation.json',dict(input_sha256=sha(a.input),
            checkpoint=str(checkpoint),model_revision=model_revision,device=a.device,assets=results))


if __name__=='__main__':
    main()
