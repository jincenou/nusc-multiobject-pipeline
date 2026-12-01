"""Contact sheets for all completed pilot groups; never changes acceptance."""
import argparse,json,hashlib
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from retired_group import retirement
p=argparse.ArgumentParser();p.add_argument('--scene',type=Path,required=True);p.add_argument('--stage',choices=['pilot','full','diagnostic','delta'],default='pilot');p.add_argument('--max-groups',type=int,default=0);a=p.parse_args();r=a.scene;o=r/('review_all' if a.stage=='pilot' else 'review_'+a.stage);o.mkdir(exist_ok=True);rows=[]
paths=sorted((r/a.stage/'groups').glob('*/audit.json'), key=lambda f:min(v['timestamp_us'] for v in json.loads(f.read_text())['views']))
paths=[f for f in paths if retirement(f) is None]
if a.max_groups>0 and len(paths)>a.max_groups:
 paths=[paths[round(i*(len(paths)-1)/max(1,a.max_groups-1))] for i in range(a.max_groups)]
for f in paths:
 d=json.loads(f.read_text())
 for v in d['views']:
  if v['projected_visible_pixels']<100:continue
  b=Image.open(f.parent/v['files']['alpha']['path']).convert('L').point(lambda x:255 if x>25 else 0).getbbox()
  if not b:continue
  b=(max(0,b[0]-30),max(0,b[1]-30),min(1600,b[2]+30),min(900,b[3]+30));rows.append(dict(audit=str(f),audit_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),camera=v['camera'],crop=b,files=v['files'],members=d['instance_tokens']))
for start in range(0,len(rows),4):
 part=rows[start:start+4];im=Image.new('RGB',(1500,300*len(part)),'#ddd');dr=ImageDraw.Draw(im)
 for k,row in enumerate(part):
  for j,key in enumerate(['gt','target','input']):
   tile=ImageOps.contain(Image.open(Path(row['audit']).parent/row['files'][key]['path']).convert('RGB').crop(row['crop']),(500,260));im.paste(tile,(500*j,300*k+30));dr.text((500*j,300*k+5),f'{start+k} '+key+' '+row['camera'],fill='black')
 im.save(o/f'page{start//4}.jpg')
(o/'index.json').write_text(json.dumps(rows,indent=2)+'\n');print(len(rows),'views',o)
