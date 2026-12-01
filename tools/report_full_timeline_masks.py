"""Readable/machine stage overlay for the new full-timeline SAM inputs."""
import argparse
from collections import Counter
import csv
import json
from html import escape
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_screening_state import read, write, sha


def pipeline_evidence(timeline):
    """Overlay completed work; mask acceptance alone never starts generation."""
    generated = {}
    for path in sorted(timeline.glob('generation*/generation/generation.json')):
        for asset in read(path)['assets']:
            if asset.get('status') != 'generated':
                continue
            token = asset['source']['instance_token']
            assert sha(asset['raw_path']) == asset['raw_sha256']
            generated.setdefault(token, []).append(dict(manifest=str(path),
                manifest_sha256=sha(path), raw_path=asset['raw_path'], raw_sha256=asset['raw_sha256']))
    published = {}
    for path in sorted(timeline.glob('production*/publication.json')):
        receipt = read(path); ref = receipt['publication']
        assert sha(ref['path']) == ref['sha256']
        groups = [json.loads(line) for line in (Path(ref['path']).parent/'groups.jsonl').read_text().splitlines()]
        assert {g['audit_sha256'] for g in groups} == set(receipt['published_audit_sha256s'])
        for group in groups:
            for token in group['instance_tokens']:
                published.setdefault(token, {})[group['audit_sha256']] = dict(
                    group_id=group['group_id'], audit_sha256=group['audit_sha256'],
                    dataset_version=receipt['dataset_version'])
    return generated, published


def report(batch):
    batch = Path(batch).resolve()
    selected = {r['instance_token']: r for r in read(batch/'selected.json')}
    index = read(batch/'mask_gallery/index.json')
    reviews = {r['index']: r for r in read(batch/'mask_visual_reviews.json')}
    progress = read(batch/'mask_review_progress.json')
    assert sha(progress['reviews']['path']) == progress['reviews']['sha256']
    assert sha(progress['index']['path']) == progress['index']['sha256']
    generated, published = pipeline_evidence(batch.parent)
    rows = []
    for entry in index['entries']:
        source = selected[entry['instance_token']]
        review = reviews.get(entry['index'])
        state = 'mask_review_pending' if not review else ('deferred_no_individual_retry'
            if review['mask_decision'] == 'reject' else 'mask_passed_pending_dedup_native_binding_and_clip')
        rows.append(dict(index=entry['index'], scene=source['scene'], display_id=source['display_id'],
            instance_token=source['instance_token'], physical_instance_token=source['physical_instance_token'],
            category=source['category'], state=state, asset_action=source['asset_action'],
            native_actor_present=entry['native_actor_present'],
            note=review['note'] if review else '', source=entry['view']['source'],
            mask=entry['view']['mask_path'], rgba=entry['view']['rgba_path'],
            gallery_page=index['pages'][(entry['index']-1)//6]['path'],
            candidate_proposal_ids=source['candidate_proposal_ids'],
            generation_ready=False, insertion_ready=False))
        token = source['instance_token']; row = rows[-1]
        row.update(completed_generation=generated.get(token, []),
            published_groups=list(published.get(token, {}).values()),
            pipeline_state='published_reviewed_clip' if token in published else
                ('generated_pending_later_checks' if token in generated else 'not_generated_in_full_timeline_stage'),
            next_action='reuse_completed_work_no_regeneration' if token in generated or token in published else state)
    summary = dict(updated=time.time(), selected=len(rows), segmentation_complete=len(index['entries']),
        reviewed=progress['reviewed'], mask_passed=progress['mask_accepted'], deferred=progress['deferred'],
        pending=progress['pending'], scenes=len({r['scene'] for r in rows}),
        stage_states=dict(Counter(r['state'] for r in rows)),
        pipeline_generated_instances=len({r['instance_token'] for r in rows if r['completed_generation']}),
        pipeline_published_instances=len({r['instance_token'] for r in rows if r['published_groups']}),
        reviews=progress['reviews'], input_package=dict(path=str(batch/'input_package.json'), sha256=sha(batch/'input_package.json')),
        note='Mask review is one stage; accepted sources still require identity dedup, removal/trajectory binding, and a complete eligible clip. No new asset generation or dataset retention is authorized by this overlay alone.')
    write(batch/'processing_handoff.json', dict(summary=summary, objects=rows))
    fields = [k for k in rows[0] if k not in ('candidate_proposal_ids', 'completed_generation', 'published_groups')]
    with (batch/'objects.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    html = '<!doctype html><meta charset="utf-8"><title>全时域非人体输入审核</title><style>body{font:15px system-ui;margin:24px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%}</style><h1>全时域非人体输入审核</h1>'
    html += f'<p>{summary["selected"]} 个新增源对象完成实际 SAM 输入；已审 {summary["reviewed"]}，通过 {summary["mask_passed"]}，本批跳过 {summary["deferred"]}，待审 {summary["pending"]}。未使用 Qwen。</p>'
    html += '<p>这里按源对象记录计数，真实实例仍按统一身份去重。源图与时刻筛选只依据原始 GT；分割通过后核查身份、资产去重和生成输入，不以 SplatAD 渲染质量或 actor 是否存在作为生成门槛。回插绑定与最终片段成员沿用既有数据集 pipeline 落实。少数问题对象直接跳过；保留已完成结果，避免重复分割。</p><p><a href="processing_handoff.json">机器工作单</a> · <a href="selected.json">现有 pipeline selected.json</a> · <a href="segmented_assets.json">实际分割输出</a> · <a href="objects.csv">对象 CSV</a></p>'
    html += f'<p>其中已有 {summary["pipeline_generated_instances"]} 个实例完成本阶段三维生成，{summary["pipeline_published_instances"]} 个实例已进入审核通过的联合片段。下表资产分流保留最初去重结果；机器工作单的 next_action 和完成证据标明复用，禁止重复生成。尚未发布到通用资产库不影响复用本批已验证文件。</p>'
    html += '<table><tr><th>序号 / 场景 / 对象</th><th>状态</th><th>资产分流</th><th>删除绑定证据</th><th>原因 / 证据</th></tr>'
    labels = dict(mask_review_pending='待目视审核', deferred_no_individual_retry='本批跳过，不反复修复', mask_passed_pending_dedup_native_binding_and_clip='分割通过，待去重、生成与片段安排')
    for r in rows:
        evidence = '已找到 actor' if r['native_actor_present'] is True else '待既有登记/归属流程'
        href = 'mask_gallery/' + Path(r['gallery_page']).name
        status = labels[r['state']] + ('；已进入发布片段' if r['published_groups'] else ('；已生成，复用现有文件' if r['completed_generation'] else ''))
        html += '<tr><td>'+escape(f'M{r["index"]:03d} {r["scene"]} {r["display_id"]}')+'</td><td>'+status+'</td><td>'+escape(r['asset_action'])+'</td><td>'+evidence+'</td><td>'+escape(r['note'])+' <a href="'+href+'">原图与实际 mask</a></td></tr>'
    html += '</table><h2>审核图页</h2>'
    for page in index['pages']:
        name = Path(page['path']).name
        html += '<details><summary>'+name+'</summary><img loading="lazy" src="mask_gallery/'+name+'"></details>'
    (batch/'report.html').write_text(html)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True)
    print(report(p.parse_args().batch))
