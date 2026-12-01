"""Make exact-image temporal review packets; no member approval or allocation."""
import argparse
import gzip
import html
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import read,write,sha,reserve
from tools.build_raw_multiobject_demo import font,CAMERAS


def prepare(cohort, scenes):
    from PIL import Image,ImageDraw,ImageOps
    cohort=Path(cohort).resolve()
    proposals=read(cohort/'center_proposals.json')
    registry=cohort/'temporal_review/packets.json'
    packets=read(registry) if registry.exists() else []
    existing={(p['scene'],p['review_id']):p for p in packets}
    for scene in scenes:
        captures_path=cohort/'scenes'/scene/'captures.json.gz'
        captures={c['capture_group_key']:c for c in json.loads(gzip.decompress(captures_path.read_bytes()))}
        selected=[p for p in proposals if p['scene']==scene]
        for index,proposal in enumerate(selected):
            reserve(cohort)
            out=cohort/'temporal_review'/scene/f'C{index+1:02d}'
            old=existing.get((scene,f'C{index+1:02d}'))
            if old:
                assert sha(old['packet'])==old['sha256'], 'Reviewed packet changed'
                saved=read(old['packet'])
                assert saved['proposal']==proposal and saved['captures_sha256']==sha(captures_path)
                assert all(sha(p['path'])==p['sha256'] for p in saved['panels'])
                continue
            if (out/'packet.json').exists():
                raise ValueError('Unindexed packet exists; reconcile its evidence before preparing again')
            out.mkdir(parents=True,exist_ok=True)
            frames=[captures[k] for k in proposal['capture_group_keys']]
            all_members={m['instance_token']:m['display_id'] for f in frames for m in f['members']}
            tokens=sorted(all_members,key=lambda t:all_members[t])
            panels=[]; source_hashes={}
            for offset in range(0,len(tokens),6):
                page_tokens=tokens[offset:offset+6]
                canvas=Image.new('RGB',(300*len(frames),65+len(page_tokens)*245),'#17232e');draw=ImageDraw.Draw(canvas)
                draw.text((8,5),f'{scene} C{index+1:02d} / native adjacent times / pending capture membership',font=font(19),fill='white')
                for col,frame in enumerate(frames):
                    rel=(frame['anchor_timestamp_us']-proposal['center_timestamp_us'])/1e6
                    draw.text((col*300+5,35),f'F{col} {rel:+.3f}s / {len(frame["members"])} proposed',font=font(16),fill='white')
                    for i,token in enumerate(page_tokens):
                        x,y=col*300,65+i*245
                        draw.text((x+4,y+2),all_members[token]+' / '+token[:8],font=font(17),fill='#ffdc62')
                        member=next((m for m in frame['members'] if m['instance_token']==token),None)
                        if not member:
                            draw.text((x+5,y+85),'No supported proposal',font=font(17),fill='#ffaaaa')
                            continue
                        view=member['selected_view'];box=view['bbox_xyxy']
                        image=Image.open(view['source']).convert('RGB')
                        cropbox=[max(0,int(box[0])-12),max(0,int(box[1])-12),min(image.width,int(box[2])+12),min(image.height,int(box[3])+12)]
                        crop=ImageOps.contain(image.crop(cropbox),(290,180))
                        canvas.paste(crop,(x+(300-crop.width)//2,y+26+(180-crop.height)//2))
                        draw.text((x+4,y+210),f'{view["camera"]} {box[2]-box[0]:.0f}x{box[3]-box[1]:.0f}px',font=font(14),fill='white')
                        draw.text((x+4,y+228),f'exposure {view["timestamp_us"]}',font=font(12),fill='white')
                        source_hashes[view['source']]=sha(view['source'])
                path=out/f'members_{offset//6:02d}.jpg';canvas.save(path,quality=94)
                panels.append(dict(path=str(path),sha256=sha(path),instance_tokens=page_tokens))
            for index_frame in sorted({0,len(frames)//2,len(frames)-1}):
                frame=frames[index_frame]
                canvas=Image.new('RGB',(1600,650),'#17232e');draw=ImageDraw.Draw(canvas)
                for i,cam in enumerate(CAMERAS):
                    exposure=next(e for e in frame['exposures'] if e['camera']==cam)
                    image=Image.open(exposure['source']).convert('RGB')
                    overlay=ImageDraw.Draw(image)
                    for member in frame['members']:
                        for view in member['source_views']:
                            if view['camera']==cam:
                                overlay.rectangle(view['bbox_xyxy'],outline='#ffdf55',width=3)
                                overlay.text((view['bbox_xyxy'][0],max(0,view['bbox_xyxy'][1]-24)),member['display_id'],font=font(24),fill='#ffdf55')
                    x,y=i%3*533,i//3*325
                    canvas.paste(image.resize((533,300)),(x,y+25))
                    draw.text((x+4,y+3),f'{cam} F{index_frame} {exposure["timestamp_us"]}',font=font(15),fill='white')
                    source_hashes[exposure['source']]=sha(exposure['source'])
                path=out/f'six_F{index_frame}.jpg';canvas.save(path,quality=94)
                panels.append(dict(path=str(path),sha256=sha(path),capture_group_key=frame['capture_group_key']))
            packet=dict(proposal=proposal,captures_source=str(captures_path),captures_sha256=sha(captures_path),
                        frames=frames,panels=panels,source_hashes=source_hashes,
                        status='pending_direct_capture_visual_review',retained_times_assigned=False)
            write(out/'packet.json',packet)
            (out/'index.html').write_text('<meta charset="utf-8"><h1>'+html.escape(scene+f' C{index+1:02d}')+'</h1>'
                '<p>真实相邻曝光审核包；未批准成员或保留时刻。黄色框只表示几何提议。</p>'+''.join(
                    '<p><img style="max-width:100%" src="'+Path(p['path']).name+'"></p>' for p in panels))
            packets.append(dict(scene=scene,review_id=f'C{index+1:02d}',packet=str(out/'packet.json'),sha256=sha(out/'packet.json'),
                                frames=len(frames),unique_annotation_instances=len(tokens),panels=len(panels)))
            # Preserve every finished packet during a long first-50 preparation.
            # Readers see either the preceding or the new complete inventory.
            packets.sort(key=lambda p:(p['scene'],p['review_id']))
            pending_registry=registry.with_name('packets.next.json')
            write(pending_registry,packets)
            pending_registry.replace(registry)
            print(scene,f'C{index+1:02d}',len(frames),len(tokens),flush=True)
    packets.sort(key=lambda p:(p['scene'],p['review_id']))
    write(registry,packets)
    return dict(packets=len(packets),panels=sum(p['panels'] for p in packets))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True);p.add_argument('--scenes',nargs='+',required=True)
    a=p.parse_args();print(prepare(a.cohort,a.scenes))
