"""Publish complete six-camera groups with explicit, hash-bound review decisions.

This is incremental acceptance under a stated review policy, not a claim of
pixel-perfect geometry, relighting, or joint-level ground truth.
"""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from capture_groups import CAMERAS

POLICY=dict(version=2,identity_and_camera='Independent raw-table contract audit plus source-bound runtime/plan',
    visible_views='Explicit visual review of removal, identity/accessories, action and occlusion',
    invisible_views='Exact input == target == removed image hashes; no fabricated synchronized camera',
    human_source_silhouette_iou_min=.65,target_blur_rejected=False,
    local_edit_background='Independent unchanged-target/asset and pixel-exact exterior checks; retain envelope and counterfactual images',
    target='Unedited native SplatAD reconstruction at the same physical exposure',
    supervision='input -> target',
    limitation='Review excludes obvious geometry/removal failures; it does not establish exact joint-level equivalence or physically exact contact shadows.')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda:file.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def decide_view(view,decision,audit_sha256):
    hashes=view['files']
    if len({hashes[s]['sha256'] for s in ['input','target','removed']})==1:
        return 'verified_no_edit'
    if decision is None or decision.get('decision')!='visual_checks_passed':
        raise ValueError('Changed exposure has no passed visual review')
    if decision['audit_sha256']!=audit_sha256:raise ValueError('Visual review refers to a different render audit')
    required={'original_person_removal','identity_accessories','external_occlusion','action','floating_fragments'}
    if not required.issubset(decision.get('checks',{})):raise ValueError('Incomplete visual review checks')
    if decision.get('source_silhouette_iou',0)<POLICY['human_source_silhouette_iou_min']:
        raise ValueError('Human source silhouette overlap below policy threshold')
    return 'visual_checks_passed'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--book',type=Path,required=True)
    p.add_argument('--decisions',type=Path,required=True)
    p.add_argument('--contracts',type=Path,action='append',required=True)
    p.add_argument('--geometry',type=Path,action='append',required=True,help='Independent source-mask triage reports for reviewed humans')
    p.add_argument('--output-root',type=Path,required=True)
    a=p.parse_args()
    from nuscenes.utils.splits import create_splits_scenes
    from audit_local_envelope import compare as compare_local_edit
    official_splits=create_splits_scenes()
    book=json.loads(a.book.read_text());review=json.loads(a.decisions.read_text())
    if digest(a.book)!=review['book_sha256']:raise ValueError('Review book changed after decisions')
    pages={p['file']:p for p in book['pages']};bound_rows={r['key']:r for p in book['pages'] for r in p['rows']}
    decisions={}
    geometry={}
    for file in a.geometry:
        report=json.loads(file.read_text())
        for row in report['results']:geometry[(str(Path(row['record']).resolve()),row['asset_id'],row['sample_data_token'])]=row
    for d in review['decisions']:
        if d['key'] in decisions:raise ValueError('Duplicate review decision')
        page=pages[d['page']];row=bound_rows[d['key']]
        if row['audit_sha256']!=d['audit_sha256'] or not any(r['key']==d['key'] for r in page['rows']):raise ValueError('Decision not bound to reviewed page')
        if digest(a.book.parent/d['page'])!=page['page_sha256'] or page['page_sha256']!=d['page_sha256']:raise ValueError('Reviewed page changed')
        measured=geometry[(str(Path(d['record']).resolve()),row['asset_id'],row['sample_data_token'])]
        if Path(measured['record']).resolve()!=Path(d['record']).resolve() or measured['silhouette_iou']!=d['source_silhouette_iou']:
            raise ValueError('Decision differs from independent source-mask evidence')
        if row.get('removal_envelope') or 'render_audit_sha256' in measured:
            if measured.get('render_audit_sha256')!=d['audit_sha256'] or measured.get('candidate_alpha_sha256')!=row['files']['alpha']['sha256'] or measured.get('plan_sha256')!=digest(Path(d['record']).parent/'plan.json'):
                raise ValueError('Geometry evidence belongs to another rendered artifact')
        decisions[d['key']]=d
    contract_rows={}
    for file in a.contracts:
        report=json.loads(file.read_text())
        if report['failures'] or report['conflicting_duplicate_exposures']:raise ValueError('Failed contract audit')
        for row in report['results']:
            if not row['contract_passed']:raise ValueError('Contract failed for record')
            contract_rows[str(Path(row['record']).resolve())]=row
    records=sorted({r['record'] for r in bound_rows.values()});accepted=[];held=[];observed={}
    for file in records:
        path=Path(file);group=path.parent;record=json.loads(path.read_text())
        # This first acceptance route covers the source-segmented human review;
        # rigid geometry needs its separate evidence, rather than a fake IoU.
        if not record['asset_id'].startswith('HN'):raise ValueError('This publisher requires human source-mask review evidence')
        audit_path=group/'rendered/audit.json';audit=json.loads(audit_path.read_text());audit_sha=digest(audit_path)
        local_edit_source=None
        if audit.get('local_edit_envelope'):
            comparison_file=group/'comparison.json';comparison=json.loads(comparison_file.read_text())
            original=Path(comparison['original'])
            if compare_local_edit(original,group/'rendered')!=comparison:raise ValueError('Local edit comparison changed')
            local_edit_source=dict(comparison=str(comparison_file),comparison_sha256=digest(comparison_file),
                original_audit=str(original/'audit.json'),original_audit_sha256=digest(original/'audit.json'),
                views=[dict(camera=v['camera'],sample_data_token=v['sample_data_token'],files={
                    'envelope':dict(path=str(group/'rendered'/f'{v["camera"]}_edit_envelope.png'),sha256=v['removal_envelope']['envelope_sha256']),
                    'full_removed':dict(path=str(group/'rendered'/f'{v["camera"]}_full_removed.png'),sha256=v['removal_envelope']['full_removed_sha256']),
                    'removed':dict(path=str(group/'rendered'/v['files']['removed']['path']),sha256=v['files']['removed']['sha256'])}) for v in audit['views']])
        contract=contract_rows.get(str(path.resolve()))
        if contract is None or contract['keys']!=record['sample_keys'] or contract['scene']!=record['scene']:raise ValueError('Missing or changed independent contract evidence')
        if record['scene'] not in official_splits[record['split']]:raise ValueError('Incorrect official scene split')
        if digest(group/'plan.json')!=audit['plan_sha256']:raise ValueError('Plan changed')
        if len(audit['views'])!=6 or {v['camera'] for v in audit['views']}!=set(CAMERAS):raise ValueError('Incomplete physical camera group')
        evidence={v['key']:v['hashes'] for v in contract['views']};views=[];reasons=[]
        for view in audit['views']:
            key=f"{record['scene']}:{view['sample_data_token']}:{','.join(record['instance_tokens'])}"
            track=f"{record['scene']}:{','.join(record['instance_tokens'])}:{view['camera']}"
            observed.setdefault(track,{})[key]=view['timestamp_us']
            if {s:view['files'][s]['sha256'] for s in ['input','target','gt']}!=evidence[key]:raise ValueError('Audit hashes differ from independent contract evidence')
            for entry in view['files'].values():
                artifact=group/'rendered'/entry['path']
                if artifact.resolve().parent!=(group/'rendered').resolve() or digest(artifact)!=entry['sha256']:raise ValueError('Changed or misplaced candidate artifact')
            try:status=decide_view(view,decisions.get(key),audit_sha)
            except ValueError as error:reasons.append(dict(key=key,reason=str(error)));continue
            views.append(dict(key=key,camera=view['camera'],sample_data_token=view['sample_data_token'],timestamp_us=view['timestamp_us'],
                acceptance=status,source_files={s:str(group/'rendered'/view['files'][s]['path']) for s in ['input','target','gt','alpha']},
                hashes={s:view['files'][s]['sha256'] for s in ['input','target','gt','alpha']}))
        if reasons:held.append(dict(source_record=str(path),reasons=reasons));continue
        if not any(v['acceptance']=='visual_checks_passed' for v in views):held.append(dict(source_record=str(path),reasons=['No reviewed edited exposure']));continue
        accepted.append(dict(source_record=str(path),source_record_sha256=digest(path),source_plan=str(group/'plan.json'),source_audit=str(audit_path),
            source_audit_sha256=audit_sha,scene=record['scene'],split=record['split'],asset_id=record['asset_id'],instance_tokens=record['instance_tokens'],
            capture_group_key=record.get('capture_group_key') or record['sample_token'],local_edit_source=local_edit_source,views=views))
    if not accepted:raise ValueError('No complete reviewed six-camera groups')
    recipe=dict(policy=POLICY,publisher_sha256=digest(__file__),book_sha256=digest(a.book),decisions_sha256=digest(a.decisions),
        contracts_sha256=[digest(p) for p in a.contracts],geometry_sha256=[digest(p) for p in a.geometry],groups=accepted)
    version=hashlib.sha256(json.dumps(recipe,sort_keys=True).encode()).hexdigest()[:16]
    root=a.output_root.resolve();versions=root/'versions';versions.mkdir(parents=True,exist_ok=True);destination=versions/version
    if destination.exists():raise ValueError('Version already exists; verify its publication rather than rewriting')
    staging=versions/(version+'.staging');staging.mkdir()
    (staging/'metadata/evidence').mkdir(parents=True)
    unique={};published=[]
    for group in accepted:
        item={k:v for k,v in group.items() if k not in ['views','source_plan','source_audit','local_edit_source']};item['views']=[]
        group_id=hashlib.sha256((group['scene']+':'+group['capture_group_key']+':'+','.join(group['instance_tokens'])).encode()).hexdigest()[:24]
        directory=staging/'metadata/groups'/group_id;directory.mkdir(parents=True)
        shutil.copyfile(group['source_plan'],directory/'plan.json');shutil.copyfile(group['source_audit'],directory/'source_audit.json')
        item.update(group_id=group_id,plan=f'metadata/groups/{group_id}/plan.json',source_audit=f'metadata/groups/{group_id}/source_audit.json',training_quality_certified=True,quality_policy_version=POLICY['version'])
        local=group['local_edit_source']
        if local:
            item['local_edit_evidence']=dict(views=[])
            for name in ['comparison','original_audit']:
                relative=f'metadata/groups/{group_id}/{name}.json'
                shutil.copyfile(local[name],staging/relative)
                if digest(staging/relative)!=local[name+'_sha256']:raise ValueError('Local evidence changed during publication')
                item['local_edit_evidence'][name]=dict(path=relative,sha256=local[name+'_sha256'])
            for evidence in local['views']:
                key=f"{group['scene']}:{evidence['sample_data_token']}:{','.join(group['instance_tokens'])}"
                sample_id=hashlib.sha256(key.encode()).hexdigest()[:24];stored=dict(camera=evidence['camera'],sample_data_token=evidence['sample_data_token'],files={})
                for name,entry in evidence['files'].items():
                    relative=f'metadata/evidence/local_edits/{sample_id}/{name}.png';target=staging/relative
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists():
                        try:os.link(entry['path'],target)
                        except OSError:shutil.copyfile(entry['path'],target)
                    if digest(target)!=entry['sha256']:raise ValueError('Local evidence hash mismatch or collision')
                    stored['files'][name]=dict(path=relative,sha256=entry['sha256'])
                item['local_edit_evidence']['views'].append(stored)
        for view in group['views']:
            key=view['key'];sample_id=hashlib.sha256(key.encode()).hexdigest()[:24];files={}
            for suffix,source in view['source_files'].items():
                folder='mask' if suffix=='alpha' else suffix;relative=f"{group['split']}/{folder}/{sample_id}.png";target=staging/relative
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():
                    try:os.link(source,target)
                    except OSError:shutil.copyfile(source,target)
                if digest(target)!=view['hashes'][suffix]:raise ValueError('Published image hash mismatch or key collision')
                files[folder]=dict(path=relative,sha256=view['hashes'][suffix])
            value={k:v for k,v in view.items() if k not in ['source_files','hashes']};value['files']=files
            if key in unique and unique[key]['files']!=files:raise ValueError('Conflicting repeated exposure')
            unique[key]=value;item['views'].append(value)
        published.append(item)
    for name,value in [('recipe',recipe),('quality_policy',POLICY),('held_groups',held)]:
        (staging/'metadata'/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')
    shutil.copyfile(a.decisions,staging/'metadata/evidence/decisions.json');shutil.copyfile(a.book,staging/'metadata/evidence/review_book_index.json')
    for i,file in enumerate(a.contracts):shutil.copyfile(file,staging/'metadata/evidence'/f'contracts_{i}.json')
    for i,file in enumerate(a.geometry):shutil.copyfile(file,staging/'metadata/evidence'/f'geometry_{i}.json')
    (staging/'metadata/evidence/pages').mkdir()
    for page in pages.values():shutil.copyfile(a.book.parent/page['file'],staging/'metadata/evidence/pages'/page['file'])
    (staging/'metadata/groups.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in published))
    (staging/'metadata/exposures.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in unique.values()))
    edited_pairs=[row for row in unique.values() if row['files']['input']['sha256']!=row['files']['target']['sha256']]
    (staging/'metadata/edited_pairs.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in edited_pairs))
    sequences=[]
    for track,observations in sorted(observed.items()):
        segment=[];previous=None
        for key,stamp in sorted(observations.items(),key=lambda item:item[1]):
            if key not in unique or (previous is not None and stamp-previous>200000):
                if segment:sequences.append(dict(track=track,keys=segment));segment=[]
            if key in unique:segment.append(key)
            previous=stamp
        if segment:sequences.append(dict(track=track,keys=segment))
    (staging/'metadata/temporal_sequences.json').write_text(json.dumps(dict(max_gap_us=200000,break_on_missing_candidate_exposure=True,
        policy='All accepted continuous frames are retained; sequences break at held exposures and gaps above 200 ms.',sequences=sequences),indent=2)+'\n')
    (staging/'metadata/observed_exposures.json').write_text(json.dumps(observed,indent=2)+'\n')
    summary=dict(version=version,groups=len(published),unique_exposure_pairs=len(unique),triplet_rgb_images=len(unique)*3,masks=len(unique),
        edited_exposure_pairs=len(edited_pairs),unchanged_exposure_pairs=len(unique)-len(edited_pairs),
        edited_pair_splits={s:sum(row['files']['input']['path'].startswith(s+'/') for row in edited_pairs) for s in ['train','val']},
        edited_pairs_index='metadata/edited_pairs.jsonl',
        assets=len({g['asset_id'] for g in published}),scenes=len({g['scene'] for g in published}),
        group_splits={s:sum(g['split']==s for g in published) for s in ['train','val']},held_groups=len(held),
        scope='Incremental reviewed subset; this publication does not approve the remaining dense candidates.',quality_policy=POLICY,
        source_recipe_sha256=digest(staging/'metadata/recipe.json'))
    (staging/'metadata/publication.json').write_text(json.dumps(summary,indent=2)+'\n')
    content='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DriveHarm–SplatAD reviewed subset</title><style>body{font:16px/1.6 system-ui;max-width:1450px;margin:auto;padding:24px;background:#eef2f6;color:#17212c}article{padding:20px;margin:24px 0;background:white}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}figure{margin:0}img{width:100%;aspect-ratio:16/9;object-fit:contain;background:#17212c}figcaption{font-size:12px}a{color:#17639b}summary{cursor:pointer}</style>'
    content+=f'<h1>已审阅六相机数据：增量版本</h1><p><strong>{len(unique)} 对已发布 pair</strong> · {len(published)} 个完整六相机组 · {len(unique)*3} 张 triplet RGB。其中 {len(edited_pairs)} 对有编辑，{len(unique)-len(edited_pairs)} 对无编辑；两者均保留在六相机输出和全部 pair 索引中。对象不可见不影响该相机 pair 的输出。train：{summary["group_splits"]["train"]} 组；val：{summary["group_splits"]["val"]} 组。</p><p>主监督 input → target。target 保留原始 SplatAD 渲染，包括模糊。本页仅包含通过当前审阅策略的子集，不代表全部候选已验收。</p><p><a href="metadata/edited_pairs.jsonl">仅有编辑视角的可选索引</a> · <a href="metadata/publication.json">发布清单与策略</a> · <a href="metadata/groups.jsonl">六相机组索引</a> · <a href="metadata/exposures.jsonl">全部曝光索引</a></p><details><summary>逐帧复查证据</summary>'
    for page in pages.values():content+=f'<p><a href="metadata/evidence/pages/{html.escape(page["file"])}">{html.escape(page["asset_id"])} / {html.escape(page["file"])}</a></p>'
    content+='</details>'
    order=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']
    for item in published:
        content+=f'<article><h2>{html.escape(item["asset_id"])} · {html.escape(item["split"])}</h2><p>{html.escape(item["scene"])} / {html.escape(item["capture_group_key"])}</p>'
        for suffix in ['input','target','gt']:
            content+=f'<details><summary>{suffix}：六个真实相机（2 × 3）</summary><div class="grid">'
            for camera in order:
                view=next(v for v in item['views'] if v['camera']==camera);path=html.escape(view['files'][suffix]['path'])
                content+=f'<figure><a href="{path}"><img loading="lazy" src="{path}"></a><figcaption>{camera} · {view["timestamp_us"]}</figcaption></figure>'
            content+='</div></details>'
        content+='</article>'
    (staging/'index.html').write_text(content+'</html>')
    staging.rename(destination)
    temporary=root/'current.next';temporary.symlink_to(Path('versions')/version);temporary.replace(root/'current')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
