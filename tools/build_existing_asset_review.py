"""Bounded per-new-asset GT/input review, preserving physical capture identities."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.one_group_per_capture import select as select_one_capture
from tools.capture_probe_index import recover as recover_capture_probes
from tools.scene_exclusions import excluded_scenes


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(rows):
    return sorted([x['camera'], x['sample_data_token'], x['timestamp_us']] for x in rows)


def build(queue, output, previous_reviews=()):
    output.mkdir(parents=True, exist_ok=False)
    root = queue.parent; records = []; display = []; redundant = []
    previous = {}
    scene_holds = excluded_scenes()
    for review_path in previous_reviews:
        review = read(review_path)
        if sha(review['source_index']) != review['source_index_sha256']:
            raise ValueError('Changed review source index '+str(review_path))
        for row in review['decisions']:
            if row['scene'] in scene_holds:
                continue
            if sha(row['audit']) != row['audit_sha256'] or sha(row['panel']) != row['panel_sha256']:
                raise ValueError('Changed inspected evidence '+str(review_path))
            key = (row['scene'], row['asset_id'], row['instance_token'], row['audit_sha256'])
            previous.setdefault(key, []).append(dict(review=str(review_path.resolve()),
                review_sha256=sha(review_path), index=row['index'], decision=row['decision']))
    for job in read(queue)['jobs']:
        if job['scene'] in scene_holds:
            records.append(dict(scene=job['scene'], state='explicit_scene_exclusion', reason=scene_holds[job['scene']]))
            continue
        folder = Path(job['manifest']).parent
        selection = read(folder/'selection.json'); source = Path(selection['source_manifest'])
        if sha(source) != selection['source_manifest_sha256']:
            raise ValueError('Changed source package '+str(source))
        spec = read(source); audits = {}; choices = []
        for path in sorted((folder/'pilot/groups').glob('*/audit.json')):
            data = read(path)
            if data.get('signal',{}).get('disposition')!='keep':
                raise ValueError('Nonfinal signal result in audit directory')
            choices.append((path,sha(path),data,'representative_review_pending'))
        selected,omitted=select_one_capture(choices)
        redundant.extend(omitted)
        for path,digest,data,_ in selected:
            audits[json.dumps(sorted(data['recipe']['exposures']))]=(path,data)
        signals = {}; capture_signals = {}
        for probe in recover_capture_probes(job['manifest'], folder/'pilot'):
            for token, member in probe['signal']['members'].items():
                if not member['eligible']:
                    capture_signals[(json.dumps(probe['exposures']), token)] = probe
        for path in (folder/'pilot/visibility_probes').glob('*/signal.json'):
            data = read(path)
            for token, member in data.get('members', {}).items():
                if not member['eligible']:
                    signals.setdefault(token, []).append(str(path))
        for requested in selection['requested_new_assets']:
            bundle = spec['bundles'][requested['bundle_index']]
            plan_path = next(Path(x['plan']) for x in bundle['members'] if read(x['plan'])['instance_token']==requested['instance_token'])
            plan = read(plan_path); key = json.dumps(signature(plan['rows']))
            record = dict(scene=job['scene'], **requested, plan=str(plan_path), plan_sha256=sha(plan_path))
            found = audits.get(key)
            if found is None or requested['instance_token'] not in found[1]['instance_tokens']:
                # Older probe receipts lack capture timestamps. A probe elsewhere
                # on this track cannot prove omission at the requested capture.
                record.update(state='omitted_from_kept_combination' if found else 'pending_or_failed_render',
                              track_probe_evidence_not_capture_specific=signals.get(requested['instance_token'],[]))
                probe = capture_signals.get((key, requested['instance_token']))
                if probe:
                    record.update(state='omitted_by_visibility_at_selected_capture', capture_probe=probe)
                records.append(record); continue
            path, data = found; observations = []
            for view in data['views']:
                for obj in view['object_visibility']:
                    if obj['instance_token']==requested['instance_token'] and obj['visible_pixels']>0:
                        observations.append((obj['visible_pixels'], view, obj))
            observations.sort(key=lambda x:(-x[0],x[1]['camera']))
            record.update(state='rendered_pending_visual_review', audit=str(path), audit_sha256=sha(path),
                          visible_cameras=[x[1]['camera'] for x in observations])
            previous_key = (job['scene'], requested['asset_id'], requested['instance_token'], sha(path))
            if previous_key in previous:
                record.update(state='prior_visual_decision_reused', previous_decisions=previous[previous_key])
                records.append(record)
                continue
            records.append(record)
            for i, (pixels, view, obj) in enumerate(observations[:2]):
                if i and (pixels<1000 or pixels<.2*observations[0][0]):
                    continue
                mask = path.parent/obj['visible_mask']
                with Image.open(mask) as image:
                    bounds = image.convert('L').point(lambda value:255 if value>25 else 0).getbbox()
                if not bounds:
                    continue
                crop=(max(0,bounds[0]-30),max(0,bounds[1]-30),min(1600,bounds[2]+30),min(900,bounds[3]+30))
                display.append(dict(index=len(display),record_index=len(records)-1,scene=job['scene'],
                    asset_id=requested['asset_id'],instance_token=requested['instance_token'],camera=view['camera'],
                    visible_pixels=pixels,visible_fraction=obj.get('visible_fraction'),crop=list(crop),
                    audit=str(path),audit_sha256=sha(path),gt=str(path.parent/view['files']['gt']['path']),
                    input=str(path.parent/view['files']['input']['path'])))
    for start in range(0,len(display),8):
        page=Image.new('RGB',(1400,1000),'#eeeeee');draw=ImageDraw.Draw(page)
        for slot,item in enumerate(display[start:start+8]):
            x=(slot%2)*700;y=(slot//2)*250
            draw.text((x+4,y+4),f"{item['index']:03d} {item['scene']} {item['camera']} {item['visible_pixels']}px | GT / input",fill='black')
            for col,key in enumerate(['gt','input']):
                with Image.open(item[key]) as image:
                    tile=ImageOps.contain(image.convert('RGB').crop(item['crop']),(345,218))
                page.paste(tile,(x+col*350,y+26))
        page.save(output/f'page{start//8:03d}.jpg',quality=92)
    result=dict(queue=str(queue.resolve()),records=records,display=display,
                counts=dict(Counter(row['state'] for row in records)),pages=(len(display)+7)//8,
                redundant_groups_excluded=redundant,
                scope='Actual requested new assets at chosen representative physical captures only. Review decisions are separate; no automatic visual acceptance.')
    (output/'index.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(counts=result['counts'],views=len(display),pages=result['pages'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--queue',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--previous-review',type=Path,action='append',default=[])
    a=p.parse_args();build(a.queue,a.output,a.previous_review)
