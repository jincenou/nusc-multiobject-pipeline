"""Build review comparisons from rendered physical camera observations."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageChops

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--variant');p.add_argument('--all-changed',action='store_true');a=p.parse_args();b=a.batch.resolve()
    out=b/('insertion_review_'+a.variant if a.variant else 'insertion_review');out.mkdir(exist_ok=True);index=[]
    jobs=[]
    for parent in sorted((b/'insertions').iterdir()):
        f=parent/a.variant if a.variant else parent
        if not (f/'render/audit.json').exists():continue
        audit=json.loads((f/'render/audit.json').read_text())
        views=[v for v in audit['views'] if len({v['files'][k]['sha256'] for k in ['input','target','removed']})>1] if a.all_changed else [max(audit['views'],key=lambda x:x['projected_visible_pixels'])]
        jobs.extend((parent.name,f,v) for v in views)
    for asset_name,f,v in jobs:
        cam=v['camera']
        alpha=Image.open(f/'render'/f'{cam}_alpha.png').convert('L');native=Image.open(f/'render'/f'{cam}_native_actor_alpha.png').convert('L')
        box=ImageChops.lighter(alpha,native).point(lambda x:255 if x>20 else 0).getbbox()
        if box is None:continue
        box=(max(0,box[0]-25),max(0,box[1]-25),min(1600,box[2]+25),min(900,box[3]+25))
        sheet=Image.new('RGB',(1602,660),'#eeeeee');draw=ImageDraw.Draw(sheet)
        for k,(label,suffix) in enumerate([('Real sensor GT','gt'),('Unedited reconstruction','target'),('Inserted candidate','input')]):
            im=Image.open(f/'render'/f'{cam}_{suffix}.png').convert('RGB');sheet.paste(im.resize((534,300)),(k*534,30))
            crop=ImageOps.contain(im.crop(box),(534,300));sheet.paste(crop,(k*534+(534-crop.width)//2,350+(300-crop.height)//2));draw.text((k*534+5,8),label,fill='black')
        draw.text((5,333),asset_name+' '+cam,fill='black');panel=out/(asset_name+('__'+cam if a.all_changed else '')+'.jpg');sheet.save(panel,quality=94)
        index.append(dict(asset=asset_name,camera=cam,panel=str(panel),audit=str(f/'render/audit.json')))
    (out/'index.json').write_text(json.dumps(index,indent=2)+'\n');print(len(index),'review panels')

if __name__=='__main__':main()
