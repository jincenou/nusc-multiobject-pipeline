"""Compact source/geometry comparisons from existing renders; no model calls."""
import argparse
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_screening_state import read, write, sha, reserve


def build(batch):
    batch = Path(batch).resolve(); output = batch / 'geometry_batch_gallery'
    assert not (output / 'index.json').exists(), 'Preserve issued geometry review evidence'
    output.mkdir(exist_ok=True); reserve(output)
    generation_path = batch / 'generation/generation.json'
    rows = read(generation_path)['assets']; pages = []; records = []
    indices = [0, 2, 4, 8, 10, 12]
    for start in range(0, len(rows), 4):
        local = rows[start:start + 4]
        sheet = Image.new('RGB', (1500, len(local) * 360), 'white'); draw = ImageDraw.Draw(sheet)
        for position, row in enumerate(local):
            assert row['status'] == 'generated'
            assert sha(row['image_path']) == row['image_sha256']
            assert sha(row['raw_path']) == row['raw_sha256']
            folder = batch / 'asset_review' / f"asset_{row['item_index']:05d}" / 'renders'
            evidence = folder / 'evidence.jpg'; heading = folder / 'heading.jpg'
            render = read(folder / 'render.json'); assert render['all_16_nonempty']
            y = position * 360
            draw.text((6, y + 4), f"{row['item_index']:02d} | {row['obj_id']} | {row['category']}", fill='black')
            with Image.open(row['image_path']) as im:
                tile = ImageOps.contain(im.convert('RGB'), (292, 320))
            sheet.paste(tile, ((300-tile.width)//2, y + 30 + (320-tile.height)//2))
            with Image.open(evidence) as im:
                assert im.size == (1280, 1376)
                for col, index in enumerate(indices):
                    x0 = index % 4 * 320; y0 = index // 4 * 344
                    tile = im.crop((x0, y0, x0 + 320, y0 + 344)).resize((200, 215))
                    sheet.paste(tile, (300 + col * 200, y + 75))
            records.append(dict(item_index=row['item_index'], obj_id=row['obj_id'],
                source=dict(path=row['image_path'], sha256=row['image_sha256']),
                raw=dict(path=row['raw_path'], sha256=row['raw_sha256']),
                evidence=dict(path=str(evidence), sha256=sha(evidence)),
                heading=dict(path=str(heading), sha256=sha(heading)),
                page=str(output / f'page{start//4:02d}.jpg'),
                displayed_generated_azimuths_deg=[render['azimuths_deg'][i] for i in indices]))
        path = output / f'page{start//4:02d}.jpg'; sheet.save(path, quality=96)
        pages.append(dict(path=str(path), sha256=sha(path), item_indices=[r['item_index'] for r in local]))
    write(output / 'index.json', dict(generation=dict(path=str(generation_path), sha256=sha(generation_path)),
        records=records, pages=pages, generated_views_per_asset=6, no_generation_repeated=True,
        note='Source plus six existing azimuth views for overall shape review. Visual decisions remain separate.'))
    return dict(objects=len(records), pages=len(pages), index=str(output / 'index.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--batch', type=Path, required=True)
    args = parser.parse_args(); print(build(args.batch))
