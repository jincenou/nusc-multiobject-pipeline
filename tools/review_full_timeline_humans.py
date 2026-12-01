"""Record exact continuous-source human decisions separately from input approval."""
import argparse
import html
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import read,write,sha,reserve


def gallery(root):
    from PIL import Image
    root=Path(root).resolve();reserve(root)
    records=[]
    for scene in read(root/'summary.json')['scenes']:
        audit=read(scene['receipt'])
        assert sha(scene['receipt'])==scene['receipt_sha256']
        for row in audit['items']:
            if not row['panels']:continue
            panel=row['panels'][0]
            assert sha(panel['path'])==panel['sha256']
            records.append(dict(scene=row['scene'],review_id=row['demo_id'],instance_token=row['instance_token'],
                audit=scene['receipt'],audit_sha256=scene['receipt_sha256'],panel=panel))
    pages=[];out=root/'source_review';out.mkdir(parents=True,exist_ok=True)
    for start in range(0,len(records),4):
        rows=records[start:start+4];canvas=Image.new('RGB',(1610,440*len(rows)))
        for i,r in enumerate(rows):canvas.paste(Image.open(r['panel']['path']).convert('RGB'),(0,i*440))
        path=out/f'page_{start//4:02d}.jpg';canvas.save(path,quality=96)
        pages.append(dict(path=str(path),sha256=sha(path),members=[r['scene']+'/'+r['review_id'] for r in rows]))
    write(out/'index.json',dict(records=records,pages=pages,status='source_sequence_review_pending',human_singleton_allowed=True))
    return len(records),len(pages)


def record(root,decisions):
    root=Path(root).resolve();out=root/'source_review';index=read(out/'index.json')
    byid={r['scene']+'/'+r['review_id']:r for r in index['records']}
    assert set(decisions)<=set(byid)
    path=out/'reviews.json'
    previous=read(path) if path.is_file() else dict(method='codex_direct_continuous_raw_image_review_no_qwen',decisions=[])
    rows={r['scene']+'/'+r['review_id']:r for r in previous['decisions']}
    for key,value in decisions.items():
        assert key not in rows,'A prior decision must be explicitly revised with provenance, not overwritten'
        r=byid[key];assert sha(r['audit'])==r['audit_sha256']
        assert sha(r['panel']['path'])==r['panel']['sha256']
        assert all(sha(s['path'])==s['sha256'] for s in r['panel']['sources'])
        decision,reason=value
        assert decision in {'proceed_to_specialized_input_checks','reject_source_sequence'} and reason
        rows[key]=dict(scene=r['scene'],review_id=r['review_id'],instance_token=r['instance_token'],decision=decision,reason=reason,
            evidence=r,source_only=True,identity_mask_pose_final_approval=False,generation_ready=False,insertion_ready=False,
            remaining_checks=['tracked_mask_one_person_and_complete_body_accessories','actual_input_identity_consistency',
                              'GVHMR_pose_and_motion_support','existing_asset_dedup','native_removal_and_exposure_binding',
                              'one_1_to_10_capture_process_and_joint_insertion'])
    previous['decisions']=[rows[k] for k in sorted(rows)]
    previous.update(reviewed=len(rows),source_sequences_proceed=sum(r['decision']=='proceed_to_specialized_input_checks' for r in rows.values()),
                    source_sequences_rejected=sum(r['decision']=='reject_source_sequence' for r in rows.values()),
                    pending=len(byid)-len(rows),generation_approved=0,insertion_approved=0,human_singleton_allowed=True)
    write(path,previous)
    render(root, index, previous)
    return {k:v for k,v in previous.items() if k!='decisions'}


def render(root, index=None, reviews=None):
    root=Path(root).resolve();out=root/'source_review'
    index=index or read(out/'index.json');reviews=reviews or read(out/'reviews.json')
    handoff=read(out/'handoff.json') if (out/'handoff.json').is_file() else None
    if handoff:assert handoff['source_review']['sha256']==sha(out/'reviews.json')
    routes={r['instance_token']:r for r in handoff['objects']} if handoff else {}
    labels={'proceed_to_specialized_input_checks':'继续检查分割与姿态', 'reject_source_sequence':'本批排除此源序列'}
    rows=[]
    for row in reviews['decisions']:
        route=routes.get(row['instance_token'],{})
        assets=', '.join(a['asset_id'] for a in route.get('matched_existing_assets',[]))
        asset_note=('已有绑定 '+assets+'；待质量和原始时间对齐' if assets else
                    '疑似跨场景已有资产，待确认' if route.get('possible_cross_scene_assets') else
                    '尚未确认可用资产；不据此立即生成' if route else '未进入资产分流')
        panel=Path(row['evidence']['panel']['path'])
        import os
        href=html.escape(os.path.relpath(panel,out),quote=True)
        rows.append('<tr><td><a href="'+href+'">'+html.escape(row['scene']+'/'+row['review_id'])+'</a></td><td>'+
            html.escape(labels[row['decision']])+'</td><td>'+html.escape(row['reason'])+'</td><td>'+html.escape(asset_note)+'</td></tr>')
    note=''
    if handoff:
        s=handoff['summary']
        note='<p>进入输入检查的候选覆盖 '+str(s['source_proceed_scene_count'])+' 个场景；'+str(s['existing_exact_asset_matches'])+' 个匹配到明确历史资产绑定，先复核已有输入与资产。另有 '+str(s['pending_cross_scene_identity_groups'])+' 组疑似跨场景同人待核验，因此候选标注数不能当作去重后真实人数。</p><p><a href="objects.csv">后续对象清单 CSV</a> · <a href="handoff.json">机器可读输入工作单</a>（mask、姿态和回插绑定未齐，不是可直接生成包）</p>'
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>人体源序列审核</title>'
        '<style>body{font:16px system-ui;color:#243044;margin:28px;max-width:1550px}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #cbd5df;text-align:left}aside{background:#fff1cd;padding:16px}a{color:#125bb8}img{max-width:100%}</style>'
        '<h1>首批 50 场景：人体真实源序列初审</h1>'
        '<aside>一个合格人体即可成片，身份、分割、姿态动作和每实例最多 10 个保留时刻的要求不变。本页逐个查看的是源窗口内 7 个有真实时间戳的曝光样例；尚未验收最终分割输入、姿态或生成资产。</aside>'
        '<p>已审 '+str(reviews['reviewed'])+' / '+str(len(index['records']))+'；继续输入检查 '+str(reviews['source_sequences_proceed'])+'；排除 '+str(reviews['source_sequences_rejected'])+'；待审 '+str(reviews['pending'])+'。本阶段生成批准 0、回插批准 0。</p>'+note+
        '<p><a href="reviews.json">逐对象判断与原始证据</a>。点击对象编号查看对应 7 帧序列。</p>'
        '<table><tr><th>场景／对象</th><th>结论</th><th>原因与下一步要求</th><th>资产衔接</th></tr>'+''.join(rows)+'</table>'+
        '<details><summary>展开全部 34 页序列对照图</summary>'+''.join('<p><img loading="lazy" src="'+Path(p['path']).name+'"></p>' for p in index['pages'])+'</details>')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--decisions',type=Path)
    a=p.parse_args();print(record(a.root,read(a.decisions)) if a.decisions else gallery(a.root))
