"""Source-bound single-view category experiment; no publication or quality approval."""
import argparse,hashlib,json,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--entry',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    row=json.loads(a.entry.read_text());view=row['view'];out=a.output.resolve()
    rejections=a.entry.resolve().parent.parent/'rejected_assets.json'
    if rejections.exists() and any(r['review_id']==row['review_id'] and not r.get('automatic_retry_allowed',False) for r in json.loads(rejections.read_text())['assets']):
        raise ValueError('User-rejected trial; automatic regeneration is disabled')
    if (out/'result.json').exists():raise ValueError('Existing trial result; refusing duplicate generation')
    for path,digest in [(view['rgba_path'],view['sha256']),(view['source'],view['source_sha256'])]:
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:raise ValueError('Reviewed input changed')
    if row['mask_review_status']!='accepted_for_category_experiment':raise ValueError('Missing visual mask review')
    native=json.loads(Path(row['native_evidence']).read_text());actor=next(x for x in native['actors'] if x['instance_token']==row['instance_token'])
    if actor['gaussians']<=0 or native['actor_position_max_error_m']>=1e-5 or native['actor_rotation_max_error']>=1e-5:raise ValueError('Missing native ownership')
    out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,'/mnt/ojc/pre_flux_pipeline')
    from asset_extraction.generation import load_reconstruction,save_gaussian
    import torch
    from PIL import Image
    torch.set_num_threads(4);config=json.loads(Path('/mnt/ojc/pre_flux_pipeline/configs/generation.example.json').read_text());started=time.time()
    torch.hub.set_dir(str(Path(config['torch_home'])/'hub'))
    if not (Path(torch.hub.get_dir())/'checkpoints/dinov2_vitl14_reg4_pretrain.pth').is_file():
        raise FileNotFoundError('Required local DINO checkpoint is unavailable; no automatic download')
    pipe=load_reconstruction(config,'B0');prepared=pipe.preprocess_image(Image.open(view['rgba_path']).convert('RGBA'))
    with torch.inference_mode():result=pipe.run(prepared,seed=config['seed'],formats=['gaussian'],preprocess_image=False)
    target=out/'raw.ply';asset=result['gaussian'][0];save_gaussian(asset,target)
    record=dict(**row,route='B0',raw_path=str(target),raw_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        input_mode='single_reviewed_real_rgba',gaussian_count=int(asset.get_xyz.shape[0]),seed=config['seed'],seconds=time.time()-started,
        quality_approved=False,library_published=False)
    (out/'result.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(generated=str(target),seconds=record['seconds'])),flush=True)

if __name__=='__main__':main()
