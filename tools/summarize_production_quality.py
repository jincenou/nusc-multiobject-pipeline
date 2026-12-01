"""Build an evidence-linked review queue from completed CPU audit reports.

This reads a running audit safely using its atomic status snapshot. Rankings
only prioritize inspection; neither a low score nor a completed audit accepts
training data. Original reports and candidate images are never modified.
"""
import argparse
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(root):
    root = root.resolve()
    status_bytes = (root / 'status.json').read_bytes()
    status = json.loads(status_bytes)
    snapshot = json.loads((root / 'snapshot.json').read_text())
    counts = Counter()
    scenes = []
    ranked = []
    retired = []
    for receipt in status['results']:
        if receipt['state'] != 'checked':
            scenes.append(dict(scene=receipt['scene'], state=receipt['state'],
                               error=receipt.get('error')))
            continue
        path = Path(receipt['output'])
        if sha(path) != receipt['output_sha256']:
            raise ValueError('Audit report changed: ' + str(path))
        report = json.loads(path.read_text())
        scene_counts = Counter(row['status'] for row in report['results'])
        counts.update(scene_counts)
        scenes.append(dict(scene=report['scene'], state='checked',
                           groups=len(report['results']), counts=dict(scene_counts)))
        for row in report['results']:
            audit = Path(row['audit'])
            retirement = audit.parent / 'retirement.json'
            if retirement.exists():
                receipt = json.loads(retirement.read_text())
                if receipt['audit_sha256'] != row['audit_sha256'] or receipt['state'] != 'retired':
                    raise ValueError('Invalid retirement evidence: ' + str(retirement))
                if sha(audit.parent / 'audit.retired.json') != row['audit_sha256']:
                    raise ValueError('Retired audit changed: ' + str(audit))
                retired.append(dict(audit=row['audit'], retirement=str(retirement)))
                continue
            if not row['views']:
                continue
            view = max(row['views'], key=lambda v: v['exterior_changed_fraction'])
            ranked.append(dict(scene=report['scene'], audit=row['audit'],
                               audit_sha256=row['audit_sha256'], status=row['status'],
                               worst_removal_view=view))
    ranked.sort(key=lambda row: row['worst_removal_view']['exterior_changed_fraction'], reverse=True)
    result = dict(created=time.time(), status_snapshot_sha256=hashlib.sha256(status_bytes).hexdigest(),
                  audit_state=status['state'], total_scenes=status['scenes_total'],
                  total_groups=status['groups_to_check'], completed_scene_reports=len(scenes),
                  groups_in_completed_reports=sum(counts.values()), counts=dict(counts),
                  excluded=snapshot['excluded'], incomplete=snapshot['incomplete'], scenes=scenes,
                  removal_review_queue=ranked, training_quality_certified=False,
                  retired_groups=retired,
                  limitation='Ranking is exterior change only. Interior remnants, asset identity, action, grounding and occlusion require separate review. Small exterior changes may be decoder effects.')
    findings_path = root / 'visual_findings.json'
    if findings_path.exists():
        result['visual_findings'] = dict(path=str(findings_path), sha256=sha(findings_path))
    def link(path, label):
        return '<a href="' + html.escape(os.path.relpath(path, root), quote=True) + '">' + html.escape(label) + '</a>'
    parts = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>全量质检进度与复核队列</title>',
             '<style>body{font:16px/1.6 system-ui;margin:30px;background:#14202d;color:#eef}a{color:#9cd3ff}td,th{padding:8px;border-bottom:1px solid #456;text-align:left}table{border-collapse:collapse}p{max-width:1000px}</style>',
             '<h1>全量质检进度与复核队列</h1>',
             f'<p>审计状态：{html.escape(status["state"])}。已完成场景报告覆盖 {sum(counts.values())} / {status["groups_to_check"]} 组；正在处理的场景尚未计入。页面为生成时快照。</p>',
             f'<p>以上为原始检查快照；其中 {len(retired)} 组已按用户要求淘汰并清理，不再进入下方候选复核队列。</p>',
             '<p>所有结果均不是训练数据验收。框外变化只能用于排查误删／解码器扩散，不能证明框内对象已经移除，也不能证明回插几何、接地或动作正确。没有按背景模糊程度淘汰数据。</p>',
             link(root / 'quality_summary.json', '完整统计与排序证据')]
    if findings_path.exists():
        parts.append(' · ' + link(root / 'visual_findings.html', '已定位的视觉问题'))
    if (root / 'visual/index.html').exists():
        parts.append(' · ' + link(root / 'visual/index.html', '所有场景首／中／末帧预览'))
    parts.append('<h2>各场景检查状态</h2><table><tr><th>场景</th><th>状态</th><th>组数</th><th>结果</th></tr>')
    by_scene = {r['scene']: r for r in scenes}
    for task in snapshot['tasks']:
        scene = task['scene']; row = by_scene.get(scene)
        label = link(root / 'visual' / (scene + '.html'), scene) if (root / 'visual' / (scene + '.html')).exists() else html.escape(scene)
        parts.append(f'<tr><td>{label}</td><td>{html.escape(row["state"] if row else "待完成")}</td><td>{len(task["audits"])}</td><td>{html.escape(json.dumps(row.get("counts", row.get("error", "")), ensure_ascii=False)) if row else "—"}</td></tr>')
    parts.append('</table><h2>框外移除变化最多的 30 组（优先复核，不是质量排名）</h2><table><tr><th>场景／相机</th><th>框外变化比例</th><th>证据</th></tr>')
    for row in ranked[:30]:
        view = row['worst_removal_view']; audit = Path(row['audit'])
        if sha(audit) != row['audit_sha256']:
            raise ValueError('Render audit changed: ' + str(audit))
        record = json.loads(audit.read_text())
        original = next(v for v in record['views'] if v['camera'] == view['camera'])
        links = [link(audit.parent / original['files'][role]['path'], role) for role in ['gt', 'target', 'removed', 'input']]
        parts.append(f'<tr><td>{html.escape(row["scene"] + " / " + view["camera"])}</td><td>{view["exterior_changed_fraction"]:.4%}</td><td>{" · ".join(links)}</td></tr>')
    parts.append('</table></html>')
    for name, content in [('quality_summary.json', json.dumps(result, indent=2) + '\n'),
                          ('quality_summary.html', ''.join(parts))]:
        temporary = root / (name + '.tmp'); temporary.write_text(content); temporary.replace(root / name)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-root', type=Path, required=True)
    result = build(parser.parse_args().audit_root)
    print(json.dumps({k: result[k] for k in ['audit_state', 'groups_in_completed_reports', 'total_groups', 'counts']}))
