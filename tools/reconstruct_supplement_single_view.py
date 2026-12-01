"""Retry a failed obstacle using its reviewed real RGBA, with explicit provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.pilot.resolve();a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'result.json').exists():raise ValueError('Retry already completed')
    sys.path.insert(0,'/mnt/ojc/pre_flux_pipeline')
    from asset_extraction.generation import load_reconstruction,save_gaussian
    import torch
    from PIL import Image
    config=json.loads(Path('/mnt/ojc/pre_flux_pipeline/configs/generation.example.json').read_text())
    segmentation=json.loads((root/'segmentation/segmentation.json').read_text())
    row=next(x for x in segmentation['assets'] if x['review_id']=='S0205')
    view=row['views'][2]
    source=Path(view['rgba_path'])
    if hashlib.sha256(source.read_bytes()).hexdigest()!=view['sha256']:
        raise ValueError('Reviewed real foreground changed')
    torch.set_num_threads(4)
    started=time.time();pipe=load_reconstruction(config,'B0')
    prepared=pipe.preprocess_image(Image.open(source).convert('RGBA'))
    with torch.inference_mode():
        result=pipe.run(prepared,seed=config['seed'],formats=['gaussian'],preprocess_image=False)
    asset=result['gaussian'][0];target=a.output/'raw.ply';save_gaussian(asset,target)
    record=dict(scene=row['scene'],instance_token=row['instance_token'],route='B0',category='barrier',
        raw_path=str(target.resolve()),raw_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        gaussian_count=int(asset.get_xyz.shape[0]),source=view,
        input_mode='single_reviewed_real_rgba_no_synthetic_view',seed=config['seed'],seconds=time.time()-started,
        replaces_failed_pilot_only=True,library_asset_regenerated=False,
        reason='Two synthetic views produced an impossible crossed barrier; retry from one source-bound real observation.',
        quality_approved=False)
    (a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='source'}),flush=True)


if __name__=='__main__':main()
