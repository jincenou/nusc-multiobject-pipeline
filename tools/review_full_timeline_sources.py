"""Build source-only galleries for new instances throughout reviewed scenes."""
import argparse
import gzip
import math
import os
from pathlib import Path
import sys
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from html import escape
import time


def write_gallery_html(dest, inventory):
    html=['<!doctype html><meta charset="utf-8"><title>'+escape(inventory['scene'])+' 全时域新增源对象</title>',
        '<style>body{font:16px system-ui;margin:24px;background:#f5f7fa;color:#253247}img{max-width:100%;height:auto}section{margin:24px 0}aside{background:#fff0c9;padding:15px}</style>',
        '<h1>'+escape(inventory['scene'])+'：全时域新增源对象</h1>',
        '<aside>这些是原始图像候选，不是资产或回插验收结果。3 个及以上合格对象即可；超过 6 个重点复核有效主体大小、遮挡、外观及资产构造适用性。页面中的数量为原始提议数，不等于合格数量。</aside>']
    review_path=dest/'source_reviews.json'
    if review_path.exists():
        review=read(review_path);decisions=review['decisions']
        html.append('<p>已逐图审核：'+str(len(decisions))+' 个；源图通过 '+str(sum(d['decision'].startswith('accept') for d in decisions))+' 个，仍待 mask、身份去重、绑定及短片段安排。</p>')
        html.append('<details><summary>逐对象结论</summary><ul>')
        for d in decisions:html.append('<li>'+escape(d['review_id']+' / '+d['decision']+'：'+d['reason'])+'</li>')
        html.append('</ul></details>')
        for decision in decisions:
            if decision.get('alternate_source_evidence'):
                obs=decision['selected_observation'];view=obs['selected_view']
                html.append('<section><h3>'+escape(decision['review_id']+'：一次补充检查后采用的源视图')+'</h3><p>'+escape(view['camera']+' / '+str(view['timestamp_us'])+' us')+'</p><img loading="lazy" src="'+escape(os.path.relpath(obs['crop'],dest),quote=True)+'"></section>')
    for panel in inventory['panels']:
        html.append('<section><p>'+escape(', '.join(panel['members']))+'</p><img loading="lazy" src="'+escape(Path(panel['path']).name,quote=True)+'"></section>')
    (dest/'index.html').write_text('\n'.join(html))

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import read,write,sha,reserve
from tools.vehicle_source_scale_policy import vehicle_scale_block
from tools.source_obstacle_policy import obstacle_source_block
from tools.build_raw_multiobject_demo import font


def gallery(root, scene):
    from PIL import Image,ImageDraw,ImageOps
    out=root/'full_timelines/scenes'/scene
    status=read(out/'scan.json')
    if sha(status['file'])!=status['file_sha256']:raise ValueError('Changed raw scan')
    dest=out/'source_gallery'
    if (dest/'index.json').exists():
        existing=read(dest/'index.json')
        if existing['raw_scan_sha256']!=status['file_sha256']:
            raise ValueError('Existing gallery has different input; preserve review and use a new version')
        if (dest/'source_reviews.json').exists():
            assert read(dest/'source_reviews.json')['inventory_sha256']==sha(dest/'index.json')
        for panel in existing['panels']:assert sha(panel['path'])==panel['sha256']
        write_gallery_html(dest,existing)
        return dict(scene=scene,objects=len(existing['members']),pages=len(existing['panels']),reused=True)
    with gzip.open(status['file'],'rt') as f:scan=json.load(f)
    old=[o for o in read(root/'batch50/objects.json') if o['scene']==scene]
    known={o['instance_token']:o for o in old}
    minimum=read(root/'batch50/object_count_policy.json')['minimum_qualified_objects_at_reference']
    new=[];dispositions=[]
    for inst in scan['instances']:
        token=inst['instance_token'];obs=inst['observations']
        if inst['batch_deferred_without_repair']:
            reason='deferred_in_current_batch_without_further_repair'
        elif inst['category'].startswith('human.'):
            reason='pending_specialized_human_intake'
        elif token in known:
            reason='reuse_existing_source_evidence_then_allocate_best_continuous_clip'
        else:
            possible=[o for o in obs if o['simultaneous_raw_rigid_count']>=minimum]
            if not possible:
                reason='no_current_three_rigid_proposal_reference_human_intake_may_change_count'
            else:
                possible.sort(key=lambda o:o['selected_view']['score'],reverse=True)
                best=possible[0]
                # Two nearby observations of the same instance are source
                # support, not two final sampling variants or retained clips.
                alt=next((o for o in possible if 150000<=abs(o['timestamp_us']-best['timestamp_us'])<=700000),None)
                views=[best]+([alt] if alt else [])
                views=[dict(o,source_sha256=sha(o['selected_view']['source'])) for o in views]
                new.append(dict(instance_token=token,category=inst['category'],
                    observations=views,episodes=inst['episodes'],raw_observation_count=len(obs)))
                reason='pending_direct_visual_review'
        dispositions.append(dict(instance_token=token,category=inst['category'],status=reason))
    new.sort(key=lambda m:(m['observations'][0]['timestamp_us'],m['instance_token']))
    for i,m in enumerate(new,1):m['review_id']=f'T{i:03d}'
    dest=out/'source_gallery';dest.mkdir(exist_ok=True);panels=[]
    for start in range(0,len(new),6):
        reserve(dest);subset=new[start:start+6];sheet=Image.new('RGB',(1440,65+350*math.ceil(len(subset)/2)),'#17212b');d=ImageDraw.Draw(sheet)
        d.text((12,9),scene+' | additional full-timeline RAW instances | source-only review',font=font(23),fill='white')
        d.text((12,39),'No asset-based selection; native crop pixels and actual timestamps retained.',font=font(17),fill='#ccd6dd')
        for j,m in enumerate(subset):
            x=j%2*720;y=65+j//2*350
            d.text((x+8,y+3),m['review_id']+' '+m['category']+' '+m['instance_token'][:8],font=font(18),fill='#ffe08c')
            for vi,o in enumerate(m['observations']):
                v=o['selected_view'];box=v['bbox_xyxy'];im=Image.open(v['source']).convert('RGB')
                b=(max(0,int(box[0])-12),max(0,int(box[1])-12),min(im.width,int(box[2])+12),min(im.height,int(box[3])+12))
                crop=im.crop(b);path=dest/f"{m['review_id']}_v{vi}.jpg";crop.save(path,quality=96)
                o.update(crop=str(path),crop_sha256=sha(path),crop_box_xyxy=b)
                crop=ImageOps.contain(crop,(350,240));sheet.paste(crop,(x+vi*360+(360-crop.width)//2,y+32+(240-crop.height)//2))
                d.text((x+vi*360+5,y+275),f"v{vi} {box[2]-box[0]:.0f}x{box[3]-box[1]:.0f}px / {v['camera']}",font=font(14),fill='white')
                d.text((x+vi*360+5,y+297),f"time {o['timestamp_us']} us",font=font(13),fill='white')
                d.text((x+vi*360+5,y+318),f"raw simultaneous: {o['simultaneous_raw_rigid_count']}",font=font(14),fill='#ccd6dd')
        path=dest/f'page_{start//6:02d}.jpg';sheet.save(path,quality=95)
        panels.append(dict(path=str(path),sha256=sha(path),members=[m['review_id'] for m in subset]))
    inventory=dict(scene=scene,raw_scan=status['file'],raw_scan_sha256=status['file_sha256'],
        prior_objects=str(root/'batch50/objects.json'),prior_objects_sha256=sha(root/'batch50/objects.json'),
        members=new,dispositions=dispositions,panels=panels,source_review_complete=False,
        retained_times_assigned=False,asset_library_used_for_selection=False)
    write(dest/'index.json',inventory)
    write_gallery_html(dest,inventory)
    print(scene,'new source instances',len(new),'pages',len(panels),flush=True)
    return dict(scene=scene,objects=len(new),pages=len(panels),reused=False)


def record(root,scene,accepted,rejections,obstacle_subtypes=None):
    """Call only after directly viewing every candidate panel and chosen crop."""
    out=root/'full_timelines/scenes'/scene/'source_gallery';inventory=read(out/'index.json')
    ids={m['review_id'] for m in inventory['members']}
    if set(accepted)&set(rejections) or set(accepted)|set(rejections)!=ids:
        raise ValueError('Explicit disposition required for every displayed instance')
    decisions=[]
    for m in inventory['members']:
        rid=m['review_id'];chosen=accepted.get(rid)
        decision='accept_source_pending_mask_dedup_and_binding' if rid in accepted else 'reject_source'
        selected=m['observations'][chosen] if rid in accepted else m['observations'][0]
        if rid in accepted:
            obstacle_block=obstacle_source_block(m['instance_token'],m['category'],(obstacle_subtypes or {}).get(rid))
            if obstacle_block:raise ValueError(rid+' obstacle source suitability: '+obstacle_block['reason'])
            block=vehicle_scale_block(root,m['instance_token'],m['category'],selected['selected_view']['size_wlh_m'])
            if block:raise ValueError(rid+' vehicle source suitability: '+block['reason'])
        assert sha(selected['selected_view']['source'])==selected['source_sha256']
        decisions.append(dict(review_id=rid,instance_token=m['instance_token'],category=m['category'],
            obstacle_subtype=(obstacle_subtypes or {}).get(rid),
            decision=decision,selected_observation=selected,
            reason='Overall visible shape and native detail support construction; masks and insertion remain separate checks.' if rid in accepted else rejections[rid]))
    for panel in inventory['panels']:assert sha(panel['path'])==panel['sha256']
    review=dict(scene=scene,inventory=str(out/'index.json'),inventory_sha256=sha(out/'index.json'),
        method='codex_direct_visual_review_no_qwen',panels=inventory['panels'],decisions=decisions,
        source_only=True,retained_times_assigned=False,full_scene_screening_complete=False)
    write(out/'source_reviews.json',review)
    write_gallery_html(out,inventory)
    print(scene,'accepted',len(accepted),'rejected',len(rejections))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--scenes',nargs='+')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    root=a.root.resolve();names=a.scenes or read(root/'batch50/scope.json')['scenes']
    if not set(names)<=set(read(root/'batch50/scope.json')['scenes']):raise ValueError('Outside fixed first-50 scope')
    results=[];errors=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(gallery,root,scene):scene for scene in names}
        for job in as_completed(jobs):
            try:results.append(job.result())
            except Exception as error:errors.append(dict(scene=jobs[job],error=repr(error)))
            write(root/'full_timelines/gallery_progress.json',dict(updated=time.time(),requested=names,completed=len(results),results=results,errors=errors))
