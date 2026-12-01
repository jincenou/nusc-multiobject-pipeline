"""Resumable source-first visual intake; no VLM calls and no asset-dependent ranking.

gallery inventories the entire existing raw scan and renders bounded source
review pages. Each decision is bound to candidate/instance/source hashes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps
from tools.source_screening_state import read, write, sha, reserve
from tools.build_raw_multiobject_demo import RUN, CAMERAS, RAW, load_scene
from tools.raw_source_candidate_policy import size_rejection,reviewed_rejection

M=RUN/'consolidated_preparation_20261128/multiobject_rebuild_v1'
R=M/'manual_screening_20261129'
FONT='/mnt/ojc/miniconda3/envs/nuscenes_localization_v2_splatad/lib/python3.10/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf'


def font(n):return ImageFont.truetype(FONT,n)


def load_scan(path):
    with gzip.open(path,'rt') as f:return json.load(f)


def record_review(scene_name,kept,rejections,output=R):
    """Call only after inspecting every page; omissions cannot silently pass."""
    folder=Path(output)/'proposals'/scene_name;source=folder/'candidate.json';row=read(source)
    kept={f'O{i:02d}'if isinstance(i,int)else i for i in kept}
    rejections={f'O{k:02d}'if isinstance(k,int)else k:v for k,v in rejections.items()}
    rigid={m['demo_id']for m in row['members']if not m['category'].startswith('human.')}
    if kept & set(rejections) or kept|set(rejections)!=rigid:
        raise ValueError(('Review must account for every nonhuman',scene_name,rigid-kept-set(rejections),(kept|set(rejections))-rigid))
    decisions=[];accepted=[]
    for m in row['members']:
        v=m['selected_view'];human=m['category'].startswith('human.')
        reject=reviewed_rejection(scene_name,m['instance_token'],row['sample_token'],v['sample_data_token']) or size_rejection(m['category'],v['bbox_xyxy'])
        if m['demo_id'] in kept and reject:raise ValueError('Hard exclusion: '+reject)
        decision='pending_human_intake'if human else'accept_source'if m['demo_id']in kept else'reject_source'
        reason=('Source image alone does not certify actual human segmentation, identity or motion support.'if human else
                'Visible body/silhouette and native detail are adequate in this view; mask, generated geometry and insertion remain separate checks.'if decision=='accept_source'else rejections[m['demo_id']])
        decisions.append(dict(demo_id=m['demo_id'],instance_token=m['instance_token'],category=m['category'],
            sample_data_token=v['sample_data_token'],source_sha256=sha(v['source']),decision=decision,reason=reason))
        if decision=='accept_source':
            accepted.append(dict(m,source_views=[v],source_review_status='accepted_for_segmentation_pilot',source_review_note=reason))
    review=dict(scene=scene_name,sample_token=row['sample_token'],candidate=str(source),candidate_sha256=sha(source),
        reviewer='codex_direct_visual_review',method='raw_images_no_qwen',decisions=decisions,
        pages=[dict(path=p,sha256=sha(p))for p in read(folder/'gallery.json')['pages']],
        source_only=True,asset_library_used_for_selection=False)
    dest=Path(output)/'reviewed'/scene_name;write(dest/'source_review.json',review)
    write(dest/'candidate.json',dict(row,members=accepted,instances=len(accepted),source_review=str(dest/'source_review.json'),
        source_review_sha256=sha(dest/'source_review.json'),excluded_after_source_review=[d for d in decisions if d['decision']=='reject_source'],
        held_human_candidates=[d for d in decisions if d['decision']=='pending_human_intake'],generation_ready=False,insertion_ready=False))
    return dict(scene=scene_name,accepted=len(accepted),rejected=len(rejections),human_pending=sum(m['category'].startswith('human.')for m in row['members']))


def gallery_one(record,output):
    out=Path(output)/'proposals'/record['scene'];reserve(out)
    if (out/'gallery.json').is_file():return read(out/'gallery.json')
    scan=load_scan(record['scan']);row=scan['centers'][0]
    # A candidate center keeps EVERY proposed member. Humans remain separate
    # pending intake, rather than silently disappearing from the source record.
    members=sorted(row['members'],key=lambda m:(CAMERAS.index(m['selected_view']['camera']),-m['selected_view']['score']))
    out.mkdir(parents=True,exist_ok=True)
    for i,m in enumerate(members,1):
        m['demo_id']=f'O{i:02d}'
        m['source_sha256']=sha(m['selected_view']['source'])
    row.update(scene=record['scene'],members=members,asset_library_used_for_selection=False,
               review_status='pending_codex_visual_source_review',sampling_default_hz=None)
    write(out/'candidate.json',row)
    pages=[]
    for pi in range(math.ceil(len(members)/6)):
        subset=members[pi*6:(pi+1)*6]
        sheet=Image.new('RGB',(1240,80+370*math.ceil(len(subset)/2)),'#17212b');draw=ImageDraw.Draw(sheet)
        draw.text((12,8),f"{row['scene']} / {row['sample_token'][:10]} / page {pi+1} / raw source proposals",font=font(22),fill='white')
        draw.text((12,40),'Native bbox pixels shown; crop display is not new image detail. ALL members remain under review.',font=font(16),fill='#ccd6dd')
        for j,m in enumerate(subset):
            v=m['selected_view'];im=Image.open(v['source']).convert('RGB');x0,y0,x1,y1=v['bbox_xyxy'];pad=12
            box=(max(0,int(x0)-pad),max(0,int(y0)-pad),min(im.width,int(x1)+pad),min(im.height,int(y1)+pad))
            crop=im.crop(box);crop.thumbnail((596,274))
            x=(j%2)*620;y=80+(j//2)*370
            sheet.paste(crop,(x+(620-crop.width)//2,y+35+(274-crop.height)//2))
            draw.text((x+10,y+2),f"{m['demo_id']}  {m['category'].split('.')[-1]}  {x1-x0:.0f}x{y1-y0:.0f}px  {v['distance_m']:.1f}m",font=font(20),fill='#ffee99')
            draw.text((x+10,y+316),v['camera']+' / '+m['instance_token'][:12],font=font(17),fill='white')
            draw.text((x+10,y+343),f"visibility {v['visibility_token']}  in frame {v['in_frame_fraction']:.2f}  views {len(m['source_views'])}",font=font(16),fill='#ccd6dd')
        p=out/f'page_{pi:02d}.jpg';sheet.save(p,quality=96);pages.append(str(p))
    scene=load_scene(row['scene']);group=scene['groups'][row['sample_token']]
    six=Image.new('RGB',(1440,600),'#17212b');d=ImageDraw.Draw(six)
    for i,c in enumerate(CAMERAS):
        sd=group[c];im=Image.open(RAW/sd['filename']).convert('RGB');dr=ImageDraw.Draw(im)
        for m in members:
            view=next((v for v in m['source_views']if v['camera']==c),None)
            if view:
                box=view['bbox_xyxy'];dr.rectangle(box,outline='#ffdd44',width=4)
                dr.text((box[0],max(0,box[1]-28)),m['demo_id'],font=font(25),fill='#ffdd44')
        im.thumbnail((480,270));x=i%3*480;y=i//3*300;six.paste(im,(x,y+25));d.text((x+5,y+2),c,font=font(18),fill='white')
    six.save(out/'six_cameras.jpg',quality=94)
    result=dict(scene=row['scene'],candidate=str(out/'candidate.json'),candidate_sha256=sha(out/'candidate.json'),
                pages=pages,six_cameras=str(out/'six_cameras.jpg'),instances=len(members),
                nonhuman=sum(not m['category'].startswith('human.')for m in members),
                status='pending_visual_review',source_scan=record['scan'])
    write(out/'gallery.json',result);return result


def gallery(output,limit,workers):
    scope=read(M/'scope_scan_v1/scope_manifest.json')
    already={r['scene']for r in read(M/'demo_round2/summary.json')['demos']}
    records=[]
    for record in scope['records']:
        status=M/'scope_scan_v1/scenes'/record['scene']/'scan.json'
        if record['excluded'] or not status.is_file():continue
        scan=read(status)
        if not scan['top_centers']:continue
        top=scan['top_centers'][0]
        records.append(dict(scene=record['scene'],scan=scan['file'],checkpoint=record['checkpoint'],
            background_diagnostic_present=record['background_diagnostic_present'],already_reviewed_demo=record['scene']in already,
            priority=(int(record['background_diagnostic_present']),top['ranking_score']),
            top_center=top,status='prior_demo_review'if record['scene']in already else'pending_visual_review'))
    records.sort(key=lambda r:r['priority'],reverse=True)
    write(Path(output)/'scope_review_queue.json',records)
    chosen=[r for r in records if not r['already_reviewed_demo']][:limit]
    done=[]
    with ProcessPoolExecutor(max_workers=workers)as pool:
        tasks={pool.submit(gallery_one,r,str(output)):r for r in chosen}
        for task in as_completed(tasks):
            result=task.result();done.append(result);print(result['scene'],result['instances'],flush=True)
    done.sort(key=lambda r:r['scene']);write(Path(output)/'gallery_index.json',done)
    print(dict(scope_candidates=len(records),new_scene_galleries=len(done),objects=sum(r['instances']for r in done)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=R)
    p.add_argument('--limit',type=int,default=40);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();gallery(a.output.resolve(),a.limit,a.workers)
