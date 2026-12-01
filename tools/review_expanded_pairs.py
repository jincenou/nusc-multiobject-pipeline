"""Build reproducible early/middle/late visual samples; never certify unseen data."""
import argparse,hashlib,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageChops,ImageOps

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
 out=a.root/'stratified_review';out.mkdir(exist_ok=True);rows=[];counts={}
 for scene in sorted(a.root.glob('scene-*')):
  groups=[]
  for path in (scene/'render/groups').glob('*/audit.json'):
   audit=json.loads(path.read_text());groups.append((min(v['timestamp_us'] for v in audit['views']),path,audit))
  groups.sort();counts[scene.name]=len(groups)
  if not groups:continue
  for idx in sorted({0,len(groups)//2,len(groups)-1}):
   _,path,audit=groups[idx]
   for view in audit['views']:
    if view['projected_visible_pixels']<50:continue
    folder=path.parent;files=view['files']
    with Image.open(folder/files['alpha']['path']) as aa,Image.open(folder/files['native_actor_alpha']['path']) as bb:
     mask=ImageChops.lighter(aa.convert('L'),bb.convert('L'));box=mask.point(lambda v:255 if v>25 else 0).getbbox()
    if box is None:box=(0,0,1600,900)
    x0,y0,x1,y1=box;pad=max(45,int(max(x1-x0,y1-y0)*.12));box=(max(0,x0-pad),max(0,y0-pad),min(1600,x1+pad),min(900,y1+pad))
    rows.append(dict(scene=scene.name,group_index=idx,group=path.parent.name,camera=view['camera'],crop=box,audit=str(path),audit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),files=files))
 for start in range(0,len(rows),4):
  selected=rows[start:start+4];canvas=Image.new('RGB',(1440,280*len(selected)),'#eeeeee');draw=ImageDraw.Draw(canvas)
  for i,row in enumerate(selected):
   folder=Path(row['audit']).parent
   for j,(key,label) in enumerate([('gt','Real sensor GT'),('target','Native reconstruction'),('input','Inserted candidate')]):
    with Image.open(folder/row['files'][key]['path']) as frame:
     tile=ImageOps.contain(frame.convert('RGB').crop(row['crop']),(480,245));canvas.paste(tile,(j*480,i*280+30))
    draw.text((j*480+4,i*280+4),f'{start+i}: {row["scene"]} #{row["group_index"]} {row["camera"]} {label}',fill='black')
  name=f'page_{start//4:02d}.jpg';canvas.save(out/name,quality=92)
  for row in selected:row['page']=name
 (out/'index.json').write_text(json.dumps(dict(scope='Early/middle/late groups, every inserted camera >=50 pixels; not full visual acceptance',scene_groups=counts,rows=rows),indent=2)+'\n')
 print(json.dumps(dict(groups=sum(counts.values()),reviewed_candidate_views=len(rows),pages=(len(rows)+3)//4,output=str(out))))
if __name__=='__main__':main()
