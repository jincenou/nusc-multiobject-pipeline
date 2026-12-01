"""Reuse existing reconstruction diagnostics for bounded direct visual review."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.source_screening_state import read, reserve, sha, write


def prepare(quality):
    quality = Path(quality).resolve()
    source = quality / 'summary.json'
    summary = read(source)
    output = quality / 'visual_review'
    receipt = output / 'gallery.json'
    if receipt.exists():
        existing = read(receipt)
        assert existing['summary_sha256'] == sha(source)
        for item in existing['panels'] + existing['source_files']:
            assert sha(item['path']) == item['sha256']
        return existing
    reserve(quality)
    output.mkdir(exist_ok=True)
    evidence = {}

    def load(ref):
        p = quality / ref['path']
        assert sha(p) == ref['sha256'], p
        im = Image.open(p).convert('RGB')
        assert im.size == (1600, 900), p
        evidence[str(p)] = dict(path=str(p), sha256=ref['sha256'])
        return im

    grouped = defaultdict(list)
    for row in summary['views']:
        target, gt = load(row['target']), load(row['gt'])
        raw = Image.open(row['real_image']).convert('RGB')
        assert raw.size == gt.size and np.array_equal(np.asarray(raw), np.asarray(gt))
        grouped[row['camera']].append(row)
    assert len(grouped) == 6 and {len(v) for v in grouped.values()} == {3}
    panels = []

    def save(panel, name, **metadata):
        reserve(output)
        p = output / name
        panel.save(p, quality=94)
        panels.append(dict(path=str(p), sha256=sha(p), **metadata))

    for slot in range(3):
        panel = Image.new('RGB', (1024, 6 * 316 + 36), '#13212d')
        draw = ImageDraw.Draw(panel)
        draw.text((8, 8), f"{summary['scene']} sample {slot}: original GT (left) / reconstruction (right)", fill='white')
        rows = []
        for i, (camera, views) in enumerate(sorted(grouped.items())):
            row = sorted(views, key=lambda v: v['index'])[slot]
            y = 36 + i * 316
            draw.text((8, y), f"{camera} index={row['index']} time={row['model_time']:.5f}s PSNR={row['psnr_db']:.2f}", fill='white')
            for j, key in enumerate(['gt', 'target']):
                panel.paste(load(row[key]).resize((512, 288)), (j * 512, y + 24))
            rows.append(dict(camera=camera, index=row['index']))
        save(panel, f'background_{slot:02}.jpg', stage='background', views=rows)
    for i, row in enumerate(summary['removal_probes']):
        target, removed = load(row['target']), load(row['removed'])
        if not row['changed_pixels']:
            continue
        delta = np.max(np.abs(np.asarray(target).astype(np.int16) - np.asarray(removed).astype(np.int16)), axis=2)
        yy, xx = np.where(delta > 0)
        box = ([max(0, int(xx.min()) - 40), max(0, int(yy.min()) - 40),
                min(1600, int(xx.max()) + 41), min(900, int(yy.max()) + 41)]
               if len(xx) else [0, 0, 1600, 900])
        panel = Image.new('RGB', (1200, 842), '#13212d')
        draw = ImageDraw.Draw(panel)
        draw.text((8, 8), f"{summary['scene']} {row['instance_token']} {row['camera']} actor={row['actor_id']}", fill='white')
        draw.text((8, 28), f"target (left) / actor removed (right); index={row['index']} changed_pixels={row['changed_pixels']} PNG max delta={delta.max()}", fill='white')
        for j, im in enumerate([target, removed]):
            panel.paste(im.resize((600, 338)), (j * 600, 52))
            crop = im.crop(box)
            crop.thumbnail((590, 420))
            panel.paste(crop, (j * 600 + (600 - crop.width) // 2, 412 + (420 - crop.height) // 2))
        save(panel, f'removal_{i:02}.jpg', stage='removal', instance_token=row['instance_token'],
             actor_id=row['actor_id'], camera=row['camera'], index=row['index'], crop_box=box,
             png_max_delta=int(delta.max()), png_changed_pixels=int(len(xx)))
    result = dict(scene=summary['scene'], summary=str(source), summary_sha256=sha(source),
                  checkpoint=summary['checkpoint'], checkpoint_sha256=sha(summary['checkpoint']),
                  panels=panels, source_files=list(evidence.values()), verified_real_gt_views=len(summary['views']),
                  visual_decision_recorded=False, asset_admission=False, publication_approved=False,
                  scope='Three sampled times per camera and the existing three-identity removal probes only')
    write(receipt, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('quality', type=Path)
    result = prepare(parser.parse_args().quality)
    print(dict(scene=result['scene'], panels=len(result['panels']), verified_files=len(result['source_files'])))
