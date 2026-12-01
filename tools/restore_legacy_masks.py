"""Restore missing masks from recorded real source boxes; no identity/quality approval."""
import argparse,hashlib,json,os,shutil,sys,time
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument('--tasks',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 import fcntl
 lock=(a.output/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 import numpy as np
 import torch
 from PIL import Image
 torch.set_num_threads(2)
 sys.path.insert(0,'/mnt/ojc/third_party/Grounded-SAM-2')
 from sam2.build_sam import build_sam2
 from sam2.sam2_image_predictor import SAM2ImagePredictor
 ck=Path('/mnt/ojc/third_party/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt');model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',str(ck),device='cuda:0');predictor=SAM2ImagePredictor(model)
 tasks=json.loads(a.tasks.read_text());counts=dict(completed=0,resumed=0,failed=0)
 def status(state,**kw):write(a.output/'status.json',dict(state=state,pid=os.getpid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),updated=time.time(),total=len(tasks),counters=counts,**kw))
 status('running')
 for task in tasks:
  ident=hashlib.sha256(json.dumps(task,sort_keys=True).encode()).hexdigest();dest=a.output/'masks'/ident;receipt=dest/'receipt.json'
  if receipt.exists():
   old=json.loads(receipt.read_text())
   if old['source_sha256']==sha(task['source_image']) and old['mask_sha256']==sha(dest/'rgba.png'):counts['resumed']+=1;continue
  while shutil.disk_usage(a.output).free<20*2**30:status('waiting_disk');time.sleep(20)
  try:
   image=Image.open(task['source_image']).convert('RGB');box=np.asarray(task['bbox_xyxy'],dtype=np.float32);assert len(box)==4 and np.isfinite(box).all() and box[2]>box[0] and box[3]>box[1]
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    predictor.set_image(np.array(image));masks,scores,_=predictor.predict(box=box,multimask_output=False)
   mask=masks[0].astype(bool);ys,xs=np.where(mask)
   if len(xs)<16:raise ValueError('Empty mask')
   crop=[max(0,int(xs.min())-16),max(0,int(ys.min())-16),min(image.width,int(xs.max())+17),min(image.height,int(ys.max())+17)]
   rgba=image.copy();rgba.putalpha(Image.fromarray(mask.astype(np.uint8)*255));dest.mkdir(parents=True,exist_ok=True);rgba.crop(crop).save(dest/'rgba.png')
   write(receipt,dict(task=task,source_sha256=sha(task['source_image']),mask_sha256=sha(dest/'rgba.png'),crop_box=crop,foreground_pixels=len(xs),sam_score=float(scores[0]),checkpoint=str(ck),task_sha256=ident,identity_approved=False,quality_approved=False,stage='mask_restored_pending_source_identity_and_visual_check'))
   counts['completed']+=1
  except Exception as e:counts['failed']+=1;write(dest/'failure.json',dict(task=task,error=repr(e)))
  status('running');print(json.dumps(counts),flush=True)
 status('finished')
if __name__=='__main__':main()
