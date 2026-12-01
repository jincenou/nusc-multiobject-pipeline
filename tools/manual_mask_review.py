"""Contact pages of actual SAM inputs, for direct review without a VLM."""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw
from tools.manual_raw_screening import font
from tools.source_screening_state import read, write, sha, valid_segment


def gallery(batch):
    batch = Path(batch)
    selected = {r['review_id']:r for r in read(batch/'selected.json')}
    rows = sorted(read(batch/'segmented_assets.json'), key=lambda r:(r['scene'],selected[r['review_id']].get('demo_id',selected[r['review_id']].get('display_id',''))))
    entries = []
    for row in rows:
        s = selected[row['review_id']]
        native_path=batch/'ownership'/row['scene']/'native.json'
        native=read(native_path) if native_path.exists() else None
        ownership=s.get('native_ownership_evidence')
        if native is None and ownership and sha(ownership['path'])==ownership['sha256']:
            native=read(ownership['path'])
        actor = next((a for a in (native or {}).get('actors',[]) if a['instance_token']==row['instance_token'] and a['gaussians']>0), None)
        for vi,v in enumerate(row['views']):
            if not valid_segment(v):
                raise ValueError('Invalid source segmentation: '+row['review_id'])
            entries.append(dict(index=len(entries)+1,review_id=row['review_id'],scene=row['scene'],
                demo_id=s.get('demo_id',s.get('display_id')),category=row['category'],instance_token=row['instance_token'],
                view_index=vi,view=v,rgba_sha256=sha(v['rgba_path']),
                asset_action=s['asset_action'],native_actor_present=bool(actor) if native else None))
    output=batch/'mask_gallery';output.mkdir(exist_ok=True)
    pages=[]
    for pi in range(math.ceil(len(entries)/6)):
        subset=entries[pi*6:pi*6+6]
        sheet=Image.new('RGB',(1240,60+365*math.ceil(len(subset)/2)),'#17212b');d=ImageDraw.Draw(sheet)
        d.text((10,10),'Actual source crop / actual masked input - explicit visual admission required',font=font(21),fill='white')
        for j,r in enumerate(subset):
            v=r['view'];x=j%2*620;y=60+j//2*365
            d.text((x+8,y),f"M{r['index']:03d}  {r['scene']}  {r['demo_id']}  {r['category'].split('.')[-1]}",font=font(20),fill='#ffee99')
            # Include the original annotated box as well as the SAM crop: a
            # mask containing only a wheel/bumper must not hide the missing body.
            a,b=v['crop_box'],v['bbox_xyxy']
            box=[max(0,int(min(a[0],b[0]))-8),max(0,int(min(a[1],b[1]))-8),
                 min(1600,int(max(a[2],b[2]))+9),min(900,int(max(a[3],b[3]))+9)]
            r['comparison_crop_box']=box
            raw=Image.open(v['source']).convert('RGB').crop(box)
            anchor=Image.new('RGB',raw.size,'white')
            rgba=Image.open(v['rgba_path']).convert('RGBA')
            anchor.paste(rgba,(a[0]-box[0],a[1]-box[1]),rgba.getchannel('A'))
            for k,im in enumerate((raw,anchor)):
                im.thumbnail((298,265));sheet.paste(im,(x+7+k*305+(298-im.width)//2,y+35+(265-im.height)//2))
            d.text((x+8,y+310),v['camera']+f" / native actor {r['native_actor_present']}",font=font(16),fill='white')
            d.text((x+8,y+337),r['asset_action'],font=font(15),fill='#ccd6dd')
        path=output/f'page_{pi:02d}.jpg';sheet.save(path,quality=97)
        pages.append(dict(path=str(path.resolve()),sha256=sha(path)))
    write(output/'index.json',dict(entries=entries,pages=pages))
    return dict(views=len(entries),pages=len(pages),output=str(output))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True)
    print(gallery(p.parse_args().batch.resolve()))
