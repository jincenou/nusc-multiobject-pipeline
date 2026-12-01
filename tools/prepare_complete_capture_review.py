"""Show every raw proposed instance and every six-camera exposure in a packet."""
import argparse
import gzip
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import read, write, sha, reserve
from tools.build_raw_multiobject_demo import CAMERAS, font
from tools.source_track_policy import category_enabled, policy as track_policy, POLICY_PATH as TRACK_POLICY


def prepare(packet_path, raw_path, output, track=None, visual_frame_indices=None):
    from PIL import Image, ImageDraw, ImageOps
    packet_path, raw_path, output = map(Path, (packet_path, raw_path, output))
    track=track or track_policy()['active_source_track']
    reserve(output.parent)
    if (output / 'index.json').exists():
        saved = read(output / 'index.json')
        assert saved.get('source_track','all') == track, 'Preserve existing evidence from a different track; choose a new output folder'
        assert saved.get('visual_frame_indices') == visual_frame_indices, 'Preserve existing visual sampling evidence'
        assert saved['packet_sha256'] == sha(packet_path)
        assert saved['raw_sha256'] == sha(raw_path)
        assert all(sha(p['path']) == p['sha256'] for p in saved['panels'])
        return saved
    import json
    raw = json.loads(gzip.decompress(raw_path.read_bytes()))
    captures = {c['capture_group_key']: c for c in raw['captures']}
    original_frames = [captures[f['capture_group_key']] for f in read(packet_path)['frames']]
    frames = [dict(f,members=[m for m in f['members'] if category_enabled(m['category'],track)]) for f in original_frames]
    indices=list(range(len(frames))) if visual_frame_indices is None else visual_frame_indices
    if not indices or indices!=sorted(set(indices)) or any(i<0 or i>=len(frames) for i in indices):
        raise ValueError('Invalid source visual sample indices')
    # Membership metadata includes every time. Contact sheets may sample a
    # short process; the index states exactly which source images were shown.
    display_frames=[(i,frames[i]) for i in indices]
    output.mkdir(parents=True, exist_ok=True)
    tokens = sorted({m['instance_token'] for f in frames for m in f['members']})
    names = {t: f'R{i+1:02d}' for i, t in enumerate(tokens)}
    panels, sources = [], {}
    for offset in range(0, len(tokens), 6):
        page_tokens = tokens[offset:offset+6]
        canvas = Image.new('RGB', (300*len(display_frames), 55+len(page_tokens)*235), '#17232e')
        draw = ImageDraw.Draw(canvas)
        for col, (frame_index,frame) in enumerate(display_frames):
            x = col*300
            draw.text((x+5, 6), f'F{frame_index} / all raw proposals', font=font(17), fill='white')
            draw.text((x+5, 29), str(frame['anchor_timestamp_us']), font=font(13), fill='white')
            for row, token in enumerate(page_tokens):
                y = 55+row*235
                member = next((m for m in frame['members'] if m['instance_token'] == token), None)
                draw.text((x+4, y), names[token]+' / '+token[:8], font=font(16), fill='#ffdc62')
                if member is None:
                    draw.text((x+4, y+80), 'No raw supported proposal', font=font(15), fill='#ffaaaa')
                    continue
                v = member['selected_view']; box = v['bbox_xyxy']
                with Image.open(v['source']) as im:
                    im = im.convert('RGB')
                    crop = im.crop((max(0,int(box[0])-12), max(0,int(box[1])-12), min(im.width,int(box[2])+12), min(im.height,int(box[3])+12)))
                    crop = ImageOps.contain(crop, (290,165))
                    canvas.paste(crop, (x+(300-crop.width)//2,y+24+(165-crop.height)//2))
                draw.text((x+4,y+192), f'{v["camera"]} {box[2]-box[0]:.0f}x{box[3]-box[1]:.0f}px', font=font(13), fill='white')
                draw.text((x+4,y+212), member['category'], font=font(13), fill='white')
                sources[v['source']] = sha(v['source'])
        path = output/f'all_members_{offset//6:02d}.jpg'; canvas.save(path,quality=94)
        panels.append(dict(path=str(path.resolve()),sha256=sha(path),instance_tokens=page_tokens))
    for frame_index, frame in display_frames:
        canvas = Image.new('RGB', (1600,650), '#17232e'); draw=ImageDraw.Draw(canvas)
        for i, cam in enumerate(CAMERAS):
            exposure=next(e for e in frame['exposures'] if e['camera']==cam)
            with Image.open(exposure['source']) as im:
                im=im.convert('RGB'); overlay=ImageDraw.Draw(im)
                for m in frame['members']:
                    for v in m['source_views']:
                        if v['camera']==cam:
                            overlay.rectangle(v['bbox_xyxy'],outline='#ffdf55',width=3)
                            overlay.text((v['bbox_xyxy'][0],max(0,v['bbox_xyxy'][1]-24)),names[m['instance_token']],font=font(24),fill='#ffdf55')
                x,y=i%3*533,i//3*325
                canvas.paste(im.resize((533,300)),(x,y+25))
            draw.text((x+4,y+3), f'{cam} F{frame_index} {exposure["timestamp_us"]}',font=font(15),fill='white')
            sources[exposure['source']]=sha(exposure['source'])
        path=output/f'all_six_F{frame_index}.jpg';canvas.save(path,quality=94)
        panels.append(dict(path=str(path.resolve()),sha256=sha(path),capture_group_key=frame['capture_group_key']))
    result=dict(packet=str(packet_path.resolve()),packet_sha256=sha(packet_path),raw=str(raw_path.resolve()),raw_sha256=sha(raw_path),
        source_track=track,track_policy=dict(path=str(TRACK_POLICY),sha256=sha(TRACK_POLICY)),visual_frame_indices=visual_frame_indices,
        out_of_track_instance_count=len({m['instance_token'] for f in original_frames for m in f['members'] if not category_enabled(m['category'],track)}),
        names=names,frames=frames,panels=panels,source_hashes=sources,status='pending_direct_review',membership_approved=False)
    write(output/'index.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet',required=True,type=Path);p.add_argument('--raw',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--track',choices=['rigid','human','all'],default=None)
    a=p.parse_args();r=prepare(a.packet,a.raw,a.output,a.track)
    print(dict(frames=len(r['frames']),raw_instances=len(r['names']),panels=len(r['panels'])))
