"""Paginate every visible physical exposure for traceable visual acceptance.

Later run roots override earlier roots by exact sample key, allowing reviewed
repair experiments to be compared without modifying the original candidates.
No image is approved by building this book.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,action='append',required=True)
    p.add_argument('--asset-id',action='append',default=[])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rows-per-page',type=int,default=6)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--local-envelope-crops',action='store_true',help='Review every changed local-envelope exposure, cropping to envelope plus inserted alpha')
    a=p.parse_args()
    from PIL import Image,ImageDraw,ImageChops
    if not 1<=a.rows_per_page<=12:raise ValueError('Use 1–12 rows per review page')
    a.output.mkdir(parents=True,exist_ok=True)
    selected={}
    for root in a.run_root:
        for path in sorted(root.glob('assets/*/groups/*/record.json')):
            record=json.loads(path.read_text())
            if a.asset_id and record['asset_id'] not in a.asset_id:continue
            audit_path=path.parent/'rendered/audit.json';audit=json.loads(audit_path.read_text())
            if a.local_envelope_crops and not audit.get('local_edit_envelope'):
                raise ValueError('Local envelope crops require an envelope render for every selected group')
            for view in audit['views']:
                key=f"{record['scene']}:{view['sample_data_token']}:{','.join(record['instance_tokens'])}"
                selected[key]=dict(key=key,asset_id=record['asset_id'],scene=record['scene'],record=str(path.resolve()),
                    audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),
                    camera=view['camera'],timestamp_us=view['timestamp_us'],sample_data_token=view['sample_data_token'],
                    projected_visible_pixels=view['projected_visible_pixels'],native_actor_alpha_mass=view['native_actor_alpha_mass'],files=view['files'],
                    removal_envelope=view.get('removal_envelope'))
    if a.local_envelope_crops:
        visible=[v for v in selected.values() if v['projected_visible_pixels'] or len({v['files'][s]['sha256'] for s in ['input','target','removed']})!=1]
    else:visible=[v for v in selected.values() if v['projected_visible_pixels'] or v['native_actor_alpha_mass']>0]
    assets={}
    for view in visible:assets.setdefault(view['asset_id'],[]).append(view)
    pages=[]
    for asset,views in sorted(assets.items()):
        views.sort(key=lambda r:(r['timestamp_us'],r['camera']))
        prefix=hashlib.sha256(asset.encode()).hexdigest()[:12]
        for start in range(0,len(views),a.rows_per_page):
            pages.append(dict(asset_id=asset,file=f'{prefix}_{start//a.rows_per_page:03d}.jpg',
                rows=views[start:start+a.rows_per_page],review_status='unreviewed'))

    def render(page):
        canvas=Image.new('RGB',(1200,260*len(page['rows'])),'white');draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(page['rows']):
            directory=Path(row['record']).parent/'rendered';camera=row['camera']
            masks=[]
            for name in (['alpha'] if a.local_envelope_crops else ['alpha','native_actor_alpha']):
                entry=row['files'][name];file=directory/entry['path']
                if hashlib.sha256(file.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Changed review mask')
                with Image.open(file) as im:masks.append(im.convert('L'))
            if a.local_envelope_crops:
                file=directory/f'{camera}_edit_envelope.png'
                if hashlib.sha256(file.read_bytes()).hexdigest()!=row['removal_envelope']['envelope_sha256']:
                    raise ValueError('Changed local edit envelope')
                with Image.open(file) as im:masks.append(im.convert('L'))
            union=ImageChops.lighter(*masks);box=union.point(lambda v:255 if v>2 else 0).getbbox()
            if box:
                x0,y0,x1,y1=box;box=(max(0,x0-35),max(0,y0-35),min(union.width,x1+35),min(union.height,y1+35))
            else:box=(0,0,union.width,union.height)
            row['crop_xyxy']=list(box)
            draw.text((5,i*260+4),f"{camera} {row['sample_data_token'][:12]} | {row['asset_id']}",fill='black')
            for j,suffix in enumerate(['gt','input','target','removed']):
                entry=row['files'][suffix];file=directory/entry['path']
                if hashlib.sha256(file.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Changed candidate image')
                with Image.open(file) as im:frame=im.convert('RGB').crop(box)
                scale=min(298/frame.width,217/frame.height,3.)
                frame=frame.resize((max(1,round(frame.width*scale)),max(1,round(frame.height*scale))),Image.Resampling.LANCZOS)
                canvas.paste(frame,(j*300,i*260+40));draw.text((j*300+5,i*260+23),suffix,fill='black')
        canvas.save(a.output/page['file'],quality=94)
        page['page_sha256']=hashlib.sha256((a.output/page['file']).read_bytes()).hexdigest()
        return page

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        pages=list(pool.map(render,pages))
    report=dict(training_quality_certified=False,unique_exposures=len(selected),visible_exposures=len(visible),
        omitted_invisible_exposures=len(selected)-len(visible),assets=len(assets),pages=pages,
        local_envelope_crops=a.local_envelope_crops,
        limitation=('Pages include every changed local-envelope exposure and recorded insertion; original full actor-deleted images remain diagnostic evidence. Background-preservation and invisible-view audits are required.' if a.local_envelope_crops else 'Pages include every exposure with nonzero recorded insertion or native actor contribution; invisible views still require contract checks.')+' A rendered page is not a review decision.')
    (a.output/'index.json').write_text(json.dumps(report,indent=2)+'\n')
    content='<!doctype html><meta charset="utf-8"><title>SplatAD exposure review</title><style>body{font:16px system-ui;max-width:1250px;margin:auto}img{width:100%;height:auto}article{margin:30px 0}</style><h1>Visible-exposure review — pending acceptance</h1>'
    content+=f'<p>{len(visible)} distinct visible exposures; {len(pages)} pages. Columns: GT / input / native target / removed. Target blur is ignored.</p>'
    for page in pages:
        content+=f'<article><h2>{html.escape(page["asset_id"])} · {page["file"]}</h2><img loading="lazy" src="{page["file"]}"></article>'
    (a.output/'START_HERE.html').write_text(content)
    print(json.dumps({k:v for k,v in report.items() if k!='pages'},indent=2))


if __name__=='__main__':main()
