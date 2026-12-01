"""Verify a published subset without trusting the publisher's summary counts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from capture_groups import CAMERAS


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def audit_local_edit(root,group,audit):
    """Recheck published counterfactual pixels without original run directories."""
    import numpy as np
    from PIL import Image
    evidence=group['local_edit_evidence'];verified=set()
    def bound(entry):
        file=root/entry['path']
        if not file.resolve().is_relative_to(root) or digest(file)!=entry['sha256']:
            raise ValueError('Changed or misplaced local edit evidence')
        return file
    comparison=json.loads(bound(evidence['comparison']).read_text())
    original=json.loads(bound(evidence['original_audit']).read_text())
    if comparison['status']!='passed_background_and_capture_checks' or comparison['edited_audit_sha256']!=group['source_audit_sha256'] or comparison['original_audit_sha256']!=evidence['original_audit']['sha256']:
        raise ValueError('Local comparison is not bound to source audits')
    for key in ['plan_sha256','scene','instance_token','checkpoint']:
        if original[key]!=audit[key]:raise ValueError('Original native evidence belongs to another source')
    if len(evidence['views'])!=6 or {v['camera'] for v in evidence['views']}!=set(CAMERAS):raise ValueError('Incomplete local evidence cameras')
    def pixels(path):
        with Image.open(path) as im:return np.asarray(im).copy()
    for view in group['views']:
        token=view['sample_data_token'];native=next(v for v in audit['views'] if v['sample_data_token']==token)
        old=next(v for v in original['views'] if v['sample_data_token']==token)
        row=next(v for v in evidence['views'] if v['sample_data_token']==token)
        for suffix in ['target','gt','alpha','native_actor_alpha']:
            if old['files'][suffix]['sha256']!=native['files'][suffix]['sha256']:raise ValueError('Native target/GT or asset projection changed')
        expected=dict(envelope=native['removal_envelope']['envelope_sha256'],full_removed=native['removal_envelope']['full_removed_sha256'],removed=native['files']['removed']['sha256'])
        if expected['full_removed']!=old['files']['removed']['sha256']:raise ValueError('Full removal is not the original counterfactual')
        arrays={}
        for name,entry in row['files'].items():
            if entry['sha256']!=expected[name]:raise ValueError('Published local evidence differs from reviewed render')
            arrays[name]=pixels(bound(entry));verified.add(entry['path'])
        if set(arrays)!=set(expected):raise ValueError('Missing local evidence image')
        target=pixels(root/view['files']['target']['path']);mask=arrays['envelope'];removed=arrays['removed']
        if mask.ndim!=2 or target.shape!=removed.shape or arrays['full_removed'].shape!=target.shape or mask.shape!=target.shape[:2]:raise ValueError('Local evidence dimensions differ')
        if int((mask>0).sum())!=native['removal_envelope']['affected_pixels']:raise ValueError('Local mask support changed')
        if np.any((removed!=target).any(-1)&(mask==0)):raise ValueError('Published removal changed unrelated background')
        if np.any((removed!=arrays['full_removed']).any(-1)&(mask==255)):raise ValueError('Published interior removal changed')
        alpha=pixels(root/view['files']['mask']['path']);rgb=pixels(root/view['files']['input']['path'])
        difference=np.abs(rgb.astype(np.int16)-target.astype(np.int16)).max(-1)
        if np.any((difference>1)&(mask==0)&(alpha==0)):raise ValueError('Published input changed unrelated background')
    return verified


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from PIL import Image
    from nuscenes.utils.splits import create_splits_scenes
    root=a.dataset.resolve();metadata=root/'metadata';publication=json.loads((metadata/'publication.json').read_text());splits=create_splits_scenes()
    groups=[json.loads(line) for line in (metadata/'groups.jsonl').read_text().splitlines()]
    exposures=[json.loads(line) for line in (metadata/'exposures.jsonl').read_text().splitlines()];bykey={r['key']:r for r in exposures}
    if len(bykey)!=len(exposures):raise ValueError('Duplicate exposure records')
    review=json.loads((metadata/'evidence/decisions.json').read_text());decisions={r['key']:r for r in review['decisions']}
    book=metadata/'evidence/review_book_index.json'
    if digest(book)!=review['book_sha256']:raise ValueError('Review index changed')
    for page in json.loads(book.read_text())['pages']:
        if digest(metadata/'evidence/pages'/page['file'])!=page['page_sha256']:raise ValueError('Reviewed page changed')
    recipe=json.loads((metadata/'recipe.json').read_text())
    if digest(metadata/'recipe.json')!=publication['source_recipe_sha256']:raise ValueError('Recipe changed')
    contracts={}
    geometry={}
    for i,expected in enumerate(recipe['geometry_sha256']):
        file=metadata/'evidence'/f'geometry_{i}.json'
        if digest(file)!=expected:raise ValueError('Source-mask evidence changed')
        for row in json.loads(file.read_text())['results']:
            geometry[(str(Path(row['record']).resolve()),row['asset_id'],row['sample_data_token'])]=row
    for i,expected in enumerate(recipe['contracts_sha256']):
        file=metadata/'evidence'/f'contracts_{i}.json'
        if digest(file)!=expected:raise ValueError('Independent contract evidence changed')
        report=json.loads(file.read_text())
        if report['failures'] or report['conflicting_duplicate_exposures']:raise ValueError('Contract failure')
        for r in report['results']:contracts[str(Path(r['record']).resolve())]=r
    verified={};references=[];scenes={};edited=0;no_edit=0;local_evidence_files=set();local_groups=0
    for group in groups:
        if len(group['views'])!=6 or {v['camera'] for v in group['views']}!=set(CAMERAS):raise ValueError('Incomplete camera group')
        if group['scene'] not in splits[group['split']]:raise ValueError('Wrong scene split')
        if group['scene'] in scenes and scenes[group['scene']]!=group['split']:raise ValueError('Cross-split scene leakage')
        scenes[group['scene']]=group['split']
        audit=json.loads((root/group['source_audit']).read_text());plan=json.loads((root/group['plan']).read_text())
        if digest(root/group['source_audit'])!=group['source_audit_sha256'] or digest(root/group['plan'])!=audit['plan_sha256']:raise ValueError('Source audit/plan changed')
        if audit.get('local_edit_envelope'):
            local_evidence_files.update(audit_local_edit(root,group,audit));local_groups+=1
        contract=contracts[str(Path(group['source_record']).resolve())];evidence={v['key']:v['hashes'] for v in contract['views']}
        for view in group['views']:
            key=view['key'];references.append(key)
            if bykey[key]!=view:raise ValueError('Group and flat exposure index disagree')
            native=next(v for v in audit['views'] if v['sample_data_token']==view['sample_data_token'])
            pose=next(v for v in plan['rows'] if v['sample_data_token']==view['sample_data_token'])
            if view['timestamp_us']!=pose['timestamp_us'] or view['camera']!=pose['camera']:raise ValueError('Exposure changed')
            for suffix,entry in view['files'].items():
                file=root/entry['path']
                if not file.resolve().is_relative_to(root):raise ValueError('Image points outside publication')
                if entry['path'] not in verified:
                    actual=digest(file)
                    with Image.open(file) as image:
                        if image.size!=(pose['width'],pose['height']):raise ValueError('Wrong image dimensions')
                    verified[entry['path']]=actual
                if verified[entry['path']]!=entry['sha256']:raise ValueError('Changed published pixels')
                original_suffix='alpha' if suffix=='mask' else suffix
                if entry['sha256']!=native['files'][original_suffix]['sha256']:raise ValueError('Publication differs from reviewed render')
                if suffix!='mask' and entry['sha256']!=evidence[key][suffix]:raise ValueError('Independent audit pixel mismatch')
            if view['acceptance']=='verified_no_edit':
                if len({native['files'][s]['sha256'] for s in ['input','target','removed']})!=1:raise ValueError('No-edit claim is false')
                no_edit+=1
            else:
                d=decisions[key]
                if d['decision']!='visual_checks_passed' or d['audit_sha256']!=group['source_audit_sha256'] or d['source_silhouette_iou']<.65:raise ValueError('Missing visual acceptance')
                measured=geometry[(str(Path(d['record']).resolve()),group['asset_id'],view['sample_data_token'])]
                if measured['silhouette_iou']!=d['source_silhouette_iou']:raise ValueError('Geometry review value changed')
                if audit.get('local_edit_envelope') or 'render_audit_sha256' in measured:
                    if measured.get('render_audit_sha256')!=group['source_audit_sha256'] or measured.get('candidate_alpha_sha256')!=native['files']['alpha']['sha256'] or measured.get('plan_sha256')!=audit['plan_sha256']:
                        raise ValueError('Geometry evidence belongs to another rendered artifact')
                edited+=1
    if set(references)!=set(bykey):raise ValueError('Orphan or missing exposures')
    sequences=json.loads((metadata/'temporal_sequences.json').read_text());sequence_keys=[]
    observed=json.loads((metadata/'observed_exposures.json').read_text())
    for sequence in sequences['sequences']:
        rows=[bykey[key] for key in sequence['keys']];sequence_keys.extend(sequence['keys']);stamps=[r['timestamp_us'] for r in rows]
        if any(not 0<b-a<=sequences['max_gap_us'] for a,b in zip(stamps,stamps[1:])):raise ValueError('Invalid temporal ordering or gap')
        if any(':'.join(r['key'].split(':')[::2])+':'+r['camera']!=sequence['track'] for r in rows):raise ValueError('Temporal track mixes instances or cameras')
        positions={key:i for i,(key,_) in enumerate(sorted(observed[sequence['track']].items(),key=lambda item:item[1]))}
        indices=[positions[key] for key in sequence['keys']]
        if any(b-a!=1 for a,b in zip(indices,indices[1:])):raise ValueError('Temporal sequence crosses a held exposure')
    if Counter(sequence_keys)!=Counter(bykey.keys()):raise ValueError('Temporal index drops or duplicates accepted frames')
    actual_files={p.relative_to(root).as_posix() for split in ['train','val'] for p in (root/split).glob('*/*.png')}
    if actual_files!=set(verified):raise ValueError('Unexpected or missing published images')
    if len(groups)!=publication['groups'] or len(bykey)!=publication['unique_exposure_pairs'] or 3*len(bykey)!=publication['triplet_rgb_images']:raise ValueError('Publication counts incorrect')
    edited_exposures={key:row for key,row in bykey.items() if row['files']['input']['sha256']!=row['files']['target']['sha256']}
    if publication['quality_policy']['version']>=2:
        training=[json.loads(line) for line in (metadata/'edited_pairs.jsonl').read_text().splitlines()]
        if len(training)!=len(edited_exposures) or {row['key']:row for row in training}!=edited_exposures:raise ValueError('Edited pair index drops, duplicates or adds an exposure')
        pair_splits={s:sum(row['files']['input']['path'].startswith(s+'/') for row in training) for s in ['train','val']}
        if publication['edited_exposure_pairs']!=len(training) or publication['unchanged_exposure_pairs']!=len(bykey)-len(training) or publication['edited_pair_splits']!=pair_splits:raise ValueError('Edited pair counts incorrect')
    report=dict(status='passed',dataset=str(root),groups=len(groups),unique_exposure_pairs=len(bykey),verified_image_files=len(verified),
        edited_exposure_pairs=len(edited_exposures),unchanged_exposure_pairs=len(bykey)-len(edited_exposures),
        local_edit_groups=local_groups,verified_local_evidence_images=len(local_evidence_files),
        group_splits=dict(Counter(g['split'] for g in groups)),temporal_segments=len(sequences['sequences']),
        reviewed_group_views=edited,no_edit_group_views=no_edit,
        scope='Publication/file/capture/review-provenance verification; visual decisions retain the explicit acceptance policy limitations.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
