"""Remove near-transparent support only after fixed-camera rendering equivalence."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from plyfile import PlyData,PlyElement

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import torch
    from gsplat import rasterization
    sys.path.insert(0,'/mnt/wmj/workspace4/pipeline');sys.path.insert(0,'/mnt/ojc/pre_flux_pipeline')
    from curate.core import load_rigid
    from asset_extraction.export import canonicalize_raw,render_evidence
    torch.set_num_threads(4)
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    ply=PlyData.read(str(a.source));v=ply['vertex'].data
    threshold=1e-4;keep=v['opacity']>=np.log(threshold/(1-threshold))
    if keep.all() or not keep.any():raise ValueError('No removable support or no retained geometry')
    filtered=a.output/'filtered_same_coordinates.ply'
    PlyData([PlyElement.describe(v[keep].copy(),'vertex')],text=False,byte_order='<').write(str(filtered))
    original=load_rigid(a.source);clean=load_rigid(filtered)
    low,high=np.quantile(clean.xyz[0],[.005,.995],axis=0);center=(low+high)/2
    radius=np.linalg.norm(high-low)/2;distance=radius/.85*2.2;size=384
    focal=.5*size*distance/radius*.85;angles=np.arange(16)*np.pi/8;elevation=np.deg2rad(12)
    direction=np.column_stack([np.cos(angles)*np.cos(elevation),np.sin(angles)*np.cos(elevation),np.full(16,np.sin(elevation))])
    eye=center+distance*direction;forward=-direction;right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right,axis=1,keepdims=True)
    rotations=np.stack([right,np.cross(forward,right),forward],axis=1);views=np.tile(np.eye(4),(16,1,1))
    views[:,:3,:3]=rotations;views[:,:3,3]=-np.einsum('bij,bj->bi',rotations,eye)
    Ks=np.tile([[focal,0,size/2],[0,focal,size/2],[0,0,1]],(16,1,1))
    tensor=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.float32)
    def render(gs):
        q=tensor(gs.rot[0]);q/=q.norm(dim=-1,keepdim=True)
        with torch.inference_mode():
            rgb,alpha,_=rasterization(tensor(gs.xyz[0]),q,tensor(gs.scale[0]),tensor(gs.opacity),tensor(gs.color),tensor(views),tensor(Ks),size,size,backgrounds=torch.full((16,3),.5,device='cuda'),packed=False)
        return rgb.cpu(),alpha.cpu()
    x,xa=render(original);y,ya=render(clean)
    rgb_error=float((x-y).abs().max());alpha_error=float((xa-ya).abs().max())
    report=dict(source=str(a.source.resolve()),source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),threshold=threshold,
        original_count=len(v),retained_count=int(keep.sum()),removed_count=int((~keep).sum()),
        original_bounds=np.quantile(original.xyz[0],[.005,.995],axis=0).tolist(),visible_bounds=[low.tolist(),high.tolist()],
        rgb_max_error=rgb_error,alpha_max_error=alpha_error,shared_view_count=16,shared_resolution=size,
        camera_matrices=views.tolist(),intrinsics=Ks.tolist(),passed=max(rgb_error,alpha_error)<=1e-6,
        note='Fixed cameras based on retained support; comparison occurs before re-centering or canonical rotation. No geometry quality approval.')
    (a.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise ValueError('Opacity pruning changed render beyond tolerance')
    canonical=canonicalize_raw(filtered,a.output/'canonical.ply',route='H',category='vehicle')
    canonical['raw_up']='+Z';canonical['input_coordinate_note']='Already Z-up review payload; H used solely to preserve up direction before new PCA.'
    canonical['sha256']=hashlib.sha256((a.output/'canonical.ply').read_bytes()).hexdigest()
    (a.output/'canonical.json').write_text(json.dumps(canonical,indent=2)+'\n')
    render_evidence(a.output/'canonical.ply',a.output/'renders',size=320)
    print(json.dumps({k:v for k,v in report.items() if k not in ['camera_matrices','intrinsics']}),flush=True)

if __name__=='__main__':main()
