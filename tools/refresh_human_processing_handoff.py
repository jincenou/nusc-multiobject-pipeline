"""Join human source review, preserved input review and native diagnostics.

Source-stage records stay immutable. This overlay tells the next stage exactly
what can be reused and which individuals must not enter an automatic retry.
"""
import argparse
from collections import Counter
import csv
from html import escape
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_screening_state import read, write, sha, reserve


def refresh(human_root):
    h = Path(human_root).resolve()
    reserve(h)
    paths = dict(source=h/'source_review/handoff.json', inputs=h/'reuse_review01/index.json',
        input_reviews=h/'reuse_review01/reviews.json', bindings=h/'bindings01/index.json',
        diagnostics=h/'diagnostics01/verification.json', visual=h/'diagnostics01/visual_reviews.json',
        queue=h/'diagnostics01/queue.json')
    docs = {k:read(p) for k,p in paths.items()}
    refs = {k:dict(path=str(p), sha256=sha(p)) for k,p in paths.items()}
    assert docs['input_reviews']['index'] == refs['inputs']
    assert docs['bindings']['summary']['source_input_review'] == refs['input_reviews']
    assert docs['visual']['verification'] == refs['diagnostics']
    assert docs['queue']['binding_index'] == refs['bindings']
    inputs = {r['instance_token']:r for r in docs['inputs']['objects']}
    input_reviews = {r['instance_token']:r for r in docs['input_reviews']['decisions']}
    bindings = {r['instance_token']:r for r in docs['bindings']['objects']}
    visual = {r['instance_token']:r for r in docs['visual']['decisions']}
    jobs = {r['asset_id']:r for r in docs['queue']['jobs']}
    published = {}
    for path in sorted(h.glob('clips*/*/publication.json')):
        receipt = read(path)
        for key in ['publication', 'clip']:
            assert sha(receipt[key]['path']) == receipt[key]['sha256']
        clip = read(receipt['clip']['path'])
        tokens = {t for frame in clip['captures'] for t in frame['members']}
        for token in tokens:
            assert token not in published, 'A human cannot receive a second retained short process'
            published[token] = (receipt, clip, dict(path=str(path), sha256=sha(path)))
    rows = []
    for source in docs['source']['objects']:
        token = source['instance_token']
        prior = inputs[token]
        ir, br, vr = input_reviews.get(token), bindings.get(token), visual.get(token)
        if vr:
            assert br and ir and ir['source_input_pose_review_passed']
            state = 'reuse_existing_pending_short_sequence_and_joint_membership' if vr['native_placement_acceptable'] else 'defer_insertion_issue_no_individual_repair'
            reason = vr['note']
        elif ir:
            assert not ir['source_input_pose_review_passed']
            state = 'defer_actual_input_issue_no_individual_repair'
            reason = ir['note']
        elif prior['state'] == 'prior_inputs_missing_or_retired_no_automatic_regeneration':
            state = 'prior_inputs_unavailable_no_automatic_regeneration'
            reason = '历史输入缺失或已退役；保留源序列通过结论，未把历史自动审核当作本轮目视排除，不自动重生。'
        else:
            assert prior['state'] == 'new_identity_needs_input_preparation'
            state = 'pending_physical_identity_dedup_and_input_preparation'
            reason = '历史构造选择表无该标注身份；先核对跨场景真实身份，再按现有 pipeline 补齐输入。无记录不等于已证明需要新生成。'
        row = {k:source[k] for k in ['scene','scene_token','log','review_id','category','instance_token','trajectory_id','cross_scene_identity_lead']}
        row.update(asset_id=prior.get('history_id'), state=state, reason=reason,
            source_record=dict(**refs['source'], select_instance_token=token),
            preserved_input_record=dict(**refs['inputs'], select_instance_token=token),
            input_review=ir, original_action_binding=br, diagnostic_visual_review=vr,
            executable_diagnostic_job=jobs.get(prior.get('history_id')),
            asset_action='reuse_existing' if vr and vr['native_placement_acceptable'] else 'hold_or_defer_no_generation_authorized_by_this_receipt',
            no_qwen_used=True, new_asset_generation_required=False if vr else None,
            planned_retained_capture_ids=[], maximum_retained_times_per_physical_instance=10,
            final_training_ready=False, clip_membership_pending=True,
            other_qualified_objects_must_be_jointly_inserted=True,
            additional_individual_repair_attempts=0)
        if token in published:
            receipt, clip, reference = published[token]
            assert vr and vr['native_placement_acceptable']
            row.update(state='published_reviewed_real_short_clip',
                reason='已复用原资产，完成真实短序列和逐时刻成员审核，按统一实例预算发布。',
                planned_retained_capture_ids=receipt['retained_capture_ids'],
                final_training_ready=True, clip_membership_pending=False,
                publication=reference, retained_clip=receipt['clip'])
        rows.append(row)
    assert len(rows) == len({r['instance_token'] for r in rows}) == 79
    summary = dict(updated=time.time(), source_reviewed=133, source_passed=79, source_rejected=54,
        actual_inputs_reviewed=len(input_reviews), actual_inputs_passed=sum(r['source_input_pose_review_passed'] for r in input_reviews.values()),
        actual_inputs_deferred=sum(not r['source_input_pose_review_passed'] for r in input_reviews.values()),
        original_action_native_bindings=len(bindings), verified_diagnostic_groups=docs['diagnostics']['verified_groups'],
        diagnostic_visual_reviewed=docs['visual']['reviewed'], diagnostic_placement_acceptable=docs['visual']['placement_acceptable'],
        diagnostic_visual_deferred=docs['visual']['deferred'], states=dict(Counter(r['state'] for r in rows)),
        pending_cross_scene_identity_groups=docs['source']['summary']['pending_cross_scene_identity_groups'],
        physical_people_count=None, new_assets_generated=0, retained_clip_packages_ready=len(published),
        final_published_groups=len({digest for receipt, _, _ in published.values() for digest in receipt['published_audit_sha256s']}),
        no_qwen_used=True, human_singleton_allowed=True, minimum_free_gib=5)
    output = dict(summary=summary, evidence=refs, objects=rows,
        next_steps=['Resolve cross-scene physical identities before generation or retained-time assignment.',
            'Use original supported real exposures to validate one short process; never cycle or extrapolate motion.',
            'Join all qualified human and nonhuman members at each capture; then enforce the global max10 ledger.',
            'Defer individual input/insertion failures without repeated repairs or regeneration.'])
    write(h/'processing_handoff.json', output)
    fields = ['scene','review_id','instance_token','asset_id','state','asset_action','reason']
    with (h/'processing_objects.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    html = '<!doctype html><meta charset="utf-8"><title>人体源审核与复用进度</title><h1>人体源审核与复用进度</h1>'
    html += '<p>133 个源序列：79 个源阶段通过、54 个排除。79 个通过项中，42 份已有实际输入已检查，33 份输入可用、9 份跳过；33 份完成六相机回插诊断，28 份基本位置/比例/姿态可用，5 份跳过。另有 27 份历史输入不可用、10 份待身份去重及输入准备。</p>'
    html += '<p>以上按标注实例计数，跨场景真实人数仍待去重。诊断不计作最终训练组合；已另行完成并发布 '+str(summary['final_published_groups'])+' 组六相机短片段时刻，来自 '+str(len(published))+' 个审核通过人体。其余仍在推进，不代表首批 50 场景已完成。</p><p><a href="source_review/index.html">源序列</a> · <a href="reuse_review01/index.html">实际输入及姿态</a> · <a href="diagnostics01/review/index.html">实际回插对照</a> · <a href="processing_handoff.json">机器工作单</a> · <a href="processing_objects.csv">CSV</a></p>'
    html += '<table><tr><th>场景 / 源编号 / 资产</th><th>状态</th><th>说明</th></tr>'
    labels = dict(reuse_existing_pending_short_sequence_and_joint_membership='复用已有资产，待短时序/联合成员',defer_insertion_issue_no_individual_repair='回插问题，本批跳过',defer_actual_input_issue_no_individual_repair='实际输入问题，本批跳过',prior_inputs_unavailable_no_automatic_regeneration='历史输入不可用，未自动重生',pending_physical_identity_dedup_and_input_preparation='待身份去重及输入准备')
    labels['published_reviewed_real_short_clip'] = '真实短片段已发布'
    for r in rows:
        html += '<tr><td>'+escape(r['scene']+' / '+r['review_id']+' / '+str(r['asset_id'] or '未绑定'))+'</td><td>'+labels[r['state']]+'</td><td>'+escape(r['reason'])+'</td></tr>'
    (h/'processing_report.html').write_text(html+'</table>')
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--human-root',type=Path,required=True)
    print(refresh(parser.parse_args().human_root))
