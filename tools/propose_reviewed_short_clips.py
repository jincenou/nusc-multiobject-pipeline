"""Inspect real adjacent captures around reviewed multiobject centers.

This is a source review proposal, not a retained-time allocation or production
approval. Asset readiness chooses which scene to process first, never which
otherwise eligible center members to omit.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_raw_multiobject_demo import load_scene, project, CAMERAS, RAW, font
from tools.source_screening_state import read, write, sha, reserve
from tools.vehicle_source_scale_policy import vehicle_scale_block


def propose(root, scene_name):
    import torch
    from PIL import Image, ImageDraw, ImageOps
    objects = [o for o in read(root/'batch50/objects.json') if o['scene'] == scene_name]
    active = [o for o in objects if o['batch_disposition'] == 'continue_required_validation'
              and not vehicle_scale_block(root,o['instance_token'])]
    count_policy=read(root/'batch50/object_count_policy.json')
    if len(active) < count_policy['minimum_qualified_objects_at_reference'] or any(o['insertion_visual_status'] !=
            'native_placement_acceptable_pending_joint_validation' for o in active):
        raise ValueError('Every active center member must be ready; no asset-dependent subsets')
    cache_path = Path(active[0]['preparation_batch'])/'ownership'/scene_name/'native.captures.pt'
    cache = torch.load(cache_path, map_location='cpu', weights_only=False)
    scene = load_scene(scene_name)
    out = root/'short_clips01'/scene_name
    reserve(out)
    desc = cache['capture_group_descriptions']
    keys = sorted(desc, key=lambda k: desc[k]['anchor_timestamp_us'])
    original = cache['rows'][active[0]['source_sample_data_token']]['sample_token']
    original_i = keys.index(original)
    center_i = max(4, min(len(keys)-5, original_i))
    chosen = keys[center_i-4:center_i+5]
    actors = {a['instance_token']: a for a in cache['result']['actors']}
    image_indices = {Path(p).name: i for i, p in enumerate(cache['images'])}
    frames = []
    # The entire raw track inventory is considered, including objects without
    # assets; any newly visible candidates must be reviewed before retention.
    for i, key in enumerate(chosen):
        group = cache['capture_groups'][key]
        exposures = [dict(camera=c, **cache['rows'][group[c]]) for c in CAMERAS]
        time = desc[key]['anchor_timestamp_us']
        proposals = []
        for token, track in scene['tracks'].items():
            ann = min(track, key=lambda a: abs(scene['idx']['sample'][a['sample_token']]['timestamp']-time))
            views = [v for c in CAMERAS if (v := project(scene, ann, cache['rows'][group[c]], c))]
            if views:
                proposals.append(dict(instance_token=token, category=views[0]['category'],
                    views=sorted(views, key=lambda v: v['score'], reverse=True)))
        by_token = {p['instance_token']: p for p in proposals}
        members = []
        for obj in active:
            token = obj['instance_token']
            track_times = [scene['idx']['sample'][a['sample_token']]['timestamp'] for a in scene['tracks'][token]]
            actor = actors[token]
            official = all(min(track_times) <= e['timestamp'] <= max(track_times) for e in exposures)
            native = all(actor['timestamps'][0] <= float(cache['cameras'].times[
                image_indices[Path(e['filename']).name]]) <= actor['timestamps'][-1] for e in exposures)
            members.append(dict(instance_token=token, demo_id=obj['demo_id'],
                views=by_token.get(token, {}).get('views', []),
                official_support_us=[min(track_times),max(track_times)],
                native_support=actor['timestamps'][::len(actor['timestamps'])-1],
                supported_all_exposures=official and native,
                official_supported=official, native_supported=native))
        frames.append(dict(index=i, group_key=key, anchor_timestamp_us=time,
            relative_to_original_us=time-desc[original]['anchor_timestamp_us'],
            exposures=exposures, members=members,
            other_raw_proposals=[p for p in proposals if p['instance_token'] not in {o['instance_token'] for o in active}]))
    panels = []
    for start in range(0,len(frames),3):
        sheet = Image.new('RGB',(1440,70+len(active)*290),'#16222d')
        d=ImageDraw.Draw(sheet)
        d.text((10,10),f'{scene_name}: RAW adjacent exposures {start}-{min(start+2,len(frames)-1)}',font=font(23),fill='white')
        for col,frame in enumerate(frames[start:start+3]):
            d.text((col*480+5,42),f"F{frame['index']} / {frame['relative_to_original_us']/1e6:+.3f}s",font=font(19),fill='white')
            for row,m in enumerate(frame['members']):
                x=col*480; y=70+row*290
                if m['views']:
                    v=m['views'][0];box=v['bbox_xyxy'];im=Image.open(v['source']).convert('RGB')
                    crop=im.crop((max(0,int(box[0])-10),max(0,int(box[1])-10),min(1600,int(box[2])+10),min(900,int(box[3])+10)))
                    crop=ImageOps.contain(crop,(466,220));sheet.paste(crop,(x+(480-crop.width)//2,y+25+(220-crop.height)//2))
                    label=f"{v['camera']} / {box[2]-box[0]:.0f}x{box[3]-box[1]:.0f}px"
                else: label='No view passes the raw proposal floor'
                d.text((x+5,y+2),m['demo_id']+' / '+m['instance_token'][:10],font=font(18),fill='#ffdd66')
                d.text((x+5,y+248),label,font=font(16),fill='white')
                d.text((x+5,y+270),'six-exposure trajectory support: '+str(m['supported_all_exposures']),font=font(14),fill='white')
        path=out/f'raw_sequence_{start//3:02d}.jpg';path.parent.mkdir(parents=True,exist_ok=True);sheet.save(path,quality=94)
        panels.append(dict(path=str(path),sha256=sha(path)))
    for frame_i in [0,4,8]:
        f=frames[frame_i];sheet=Image.new('RGB',(1440,600),'#16222d');d=ImageDraw.Draw(sheet)
        for i,e in enumerate(f['exposures']):
            im=Image.open(RAW/e['filename']).convert('RGB');im=im.resize((480,270))
            x=i%3*480;y=i//3*300;sheet.paste(im,(x,y+25));d.text((x+4,y+2),f"F{frame_i} {e['camera']}",font=font(18),fill='white')
        path=out/f'raw_six_F{frame_i}.jpg';sheet.save(path,quality=94);panels.append(dict(path=str(path),sha256=sha(path)))
    result=dict(scene=scene_name, captures=str(cache_path), checkpoint=cache['result']['checkpoint'],
        source_report_sha256=sha(root/'batch50/objects.json'), original_center=original,
        proposed_center=chosen[4], center_shift_us=desc[chosen[4]]['anchor_timestamp_us']-desc[original]['anchor_timestamp_us'],
        members=active, frames=frames, panels=panels, status='pending_direct_temporal_source_review',
        retained_times_assigned=False, sampling_default_hz=None,
        policy='Adjacent real exposures for review; choose one ordered interval once, <=10 per real instance across all clips.')
    write(out/'proposal.json',result)
    print(json.dumps(dict(scene=scene_name, frames=len(frames), members=len(active), center_shift_us=result['center_shift_us'],
                         support_counts=[sum(m['supported_all_exposures'] for m in f['members']) for f in frames])),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--scenes',nargs='+',required=True)
    a=p.parse_args()
    for s in a.scenes:propose(a.root.resolve(),s)
