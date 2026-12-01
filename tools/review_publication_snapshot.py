"""Prepare representative GT/reference/input sheets, without approving outputs."""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
from retired_group import retirement


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(run, previous=None):
    snapshot = json.loads((run/'audit/snapshot.json').read_text())
    output = run/'review'; output.mkdir(exist_ok=True)
    old_rows = []
    old_tasks = {}
    if previous:
        old_rows = json.loads((previous/'selection.json').read_text())['rows']
        prior_snapshot = previous.parent/'audit/snapshot.json'
        if prior_snapshot.exists():
            old_tasks = {t['scene']: dict(t['audits']) for t in
                         json.loads(prior_snapshot.read_text())['tasks']}
    selection, sheets = [], []
    for task in snapshot['tasks']:
        scene = task['scene']
        expected = dict(task['audits'])
        old = [r for r in old_rows if r['scene'] == scene]
        # Only reuse a sheet whose exact sampled audits are in this snapshot.
        reusable = (old and all(expected.get(r['audit']) == r['audit_sha256'] for r in old)
                    and old_tasks.get(scene)
                    and all(expected.get(p) == digest for p, digest in old_tasks[scene].items()))
        if reusable and expected == old_tasks[scene]:
            path = previous/(scene+'.jpg')
            (output/path.name).write_bytes(path.read_bytes())
            selection.extend(old)
            sheets.append(dict(scene=scene, sheet=path.name, reused_from=str(path)))
            continue
        entries = []
        for name, digest in task['audits']:
            if reusable and old_tasks[scene].get(name) == digest:
                continue
            path = Path(name)
            if retirement(path) is not None:
                continue
            if sha(path) != digest:
                raise ValueError('Changed audit: '+name)
            audit = json.loads(path.read_text())
            view = max(audit['views'], key=lambda v:v.get('projected_visible_pixels', 0))
            entries.append((min(v['timestamp_us'] for v in audit['views']), name, digest, view))
        entries.sort(key=lambda x:(x[0], x[1]))
        if not entries and reusable:
            # Only newly retired evidence was added; prior visual samples suffice.
            path = previous/(scene+'.jpg')
            (output/path.name).write_bytes(path.read_bytes())
            selection.extend(old)
            sheets.append(dict(scene=scene, sheet=path.name, reused_from=str(path)))
            continue
        indices = {0, len(entries)//2, len(entries)-1,
                   max(range(len(entries)), key=lambda i:entries[i][3].get('projected_visible_pixels', 0))}
        chosen = [entries[i] for i in sorted(indices)]
        sheet = Image.new('RGB', (1500, 300*len(chosen)), '#ddd')
        draw = ImageDraw.Draw(sheet)
        for i, (stamp, name, digest, view) in enumerate(chosen):
            parent = Path(name).parent
            with Image.open(parent/view['files']['alpha']['path']) as alpha:
                box = alpha.convert('L').point(lambda v:255 if v>25 else 0).getbbox()
            if box:
                box=(max(0,box[0]-40),max(0,box[1]-40),min(1600,box[2]+40),min(900,box[3]+40))
            else:
                box=(0,0,1600,900)
            for j, role in enumerate(['gt','target','input']):
                with Image.open(parent/view['files'][role]['path']) as image:
                    tile = ImageOps.contain(image.convert('RGB').crop(box), (500,260))
                sheet.paste(tile,(500*j,300*i+35))
                draw.text((500*j+5,300*i+4),f'{scene} {view["camera"]} {role}',fill='black')
                draw.text((500*j+5,300*i+19),str(stamp),fill='black')
            selection.append(dict(scene=scene,audit=name,audit_sha256=digest,camera=view['camera'],timestamp_us=stamp,crop=box))
        if reusable:
            with Image.open(previous/(scene+'.jpg')) as prior:
                combined = Image.new('RGB', (1500, prior.height+sheet.height), '#ddd')
                combined.paste(prior, (0,0))
                combined.paste(sheet, (0,prior.height))
                sheet = combined
            selection.extend(old)
        sheet.save(output/(scene+'.jpg'),quality=92)
        sheets.append(dict(scene=scene,sheet=scene+'.jpg',reused_from=None))
    result=dict(rows=selection,sheets=sheets,approved=False,
                method='Retain exact prior sampled audits; new scenes sample first/middle/last and largest visible group. Sheets show the largest visible camera; not exhaustive visual certification.')
    (output/'selection.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(scenes=len(sheets),new_sheets=sum(s['reused_from'] is None for s in sheets),samples=len(selection),approved=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--previous',type=Path)
    a=p.parse_args();build(a.run,a.previous)
