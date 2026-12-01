"""Show GT/input for each member through a verified joint clip; never approve it."""
import argparse
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_screening_state import read, write, sha


def build(folder):
    folder = folder.resolve()
    verification = read(folder/'sequence_review/verification.json')
    assert verification['exact_membership_and_source_gt_verified']
    out = folder/'sequence_review/details'
    assert not (folder/'sequence_review/decisions.json').exists()
    out.mkdir(exist_ok=True)
    frames = []
    for row in verification['groups']:
        path = Path(row['audit']['path'])
        assert sha(path) == row['audit']['sha256']
        frames.append((path.parent, read(path)))
    tokens = sorted({t for _, a in frames for t in a['instance_tokens']})
    font = ImageFont.load_default(size=17)
    panels = []
    for token in tokens:
        scores = {}
        for _, audit in frames:
            for view in audit['views']:
                for row in view['object_visibility']:
                    if row['instance_token'] == token:
                        scores[view['camera']] = scores.get(view['camera'], 0) + row['visible_pixels']
        camera = max(scores, key=scores.get)
        sheet = Image.new('RGB', (1200, 55+270*len(frames)), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 8), token+' | '+camera+' | GT left / INPUT right', font=font, fill='black')
        evidence = []
        for i, (directory, audit) in enumerate(frames):
            view = next(v for v in audit['views'] if v['camera'] == camera)
            obj = next(v for v in view['object_visibility'] if v['instance_token'] == token)
            mask = Image.open(directory/obj['visible_mask']).convert('L')
            box = mask.getbbox()
            if box:
                x0, y0, x1, y1 = box
                box = (max(0, x0-65), max(0, y0-65), min(1600, x1+65), min(900, y1+65))
            else:
                box = (0, 0, 1600, 900)
            draw.text((10, 55+270*i), f'F{i} exposure={view["timestamp_us"]} visible={obj["visible_pixels"]}', font=font, fill='black')
            for j, role in enumerate(['gt', 'input']):
                entry = view['files'][role]; path = directory/entry['path']
                assert sha(path) == entry['sha256']
                image = ImageOps.contain(Image.open(path).convert('RGB').crop(box), (590, 235))
                sheet.paste(image, (j*600+(600-image.width)//2, 80+270*i+(235-image.height)//2))
            evidence.append(dict(timestamp_us=view['timestamp_us'], sample_data_token=view['sample_data_token'],
                crop_xyxy=list(box), visible_pixels=obj['visible_pixels']))
        path = out/(token+'.jpg'); sheet.save(path, quality=96)
        panels.append(dict(path=str(path), sha256=sha(path), instance_token=token, camera=camera, frames=evidence))
    # The previous verifier already produced start/middle/last overviews. Add
    # the remaining full-camera views so the entire short process is inspectable.
    for i, (directory, audit) in enumerate(frames):
        if i in {0, len(frames)//2, len(frames)-1}:
            continue
        sheet = Image.new('RGB', (1600, 1440), 'white'); draw = ImageDraw.Draw(sheet)
        for k, view in enumerate(audit['views']):
            x, y = k%2*800, k//2*480
            draw.text((x+8, y+8), view['camera']+' '+str(view['timestamp_us']), font=font, fill='black')
            image = Image.open(directory/view['files']['input']['path']).convert('RGB')
            sheet.paste(image.resize((800,450)), (x,y+30))
        path = out/f'six_F{i}.jpg'; sheet.save(path, quality=95)
        panels.append(dict(path=str(path), sha256=sha(path), frame_index=i))
    write(out/'index.json', dict(verification_sha256=sha(folder/'sequence_review/verification.json'),
        panels=panels, visual_review_pending=True))
    print('Review panels:', len(panels))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    build(parser.parse_args().folder)
