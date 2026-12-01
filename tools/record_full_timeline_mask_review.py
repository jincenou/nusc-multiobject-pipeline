"""Append direct mask decisions in the existing supplement pipeline schema."""
from collections import Counter
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,valid_segment


def record(batch,indices,rejections,notes=None):
    batch=Path(batch).resolve();notes=notes or {}
    index_path=batch/'mask_gallery/index.json';index=read(index_path)
    entries={r['index']:r for r in index['entries']}
    assert set(rejections)<=set(indices) and len(indices)==len(set(indices))
    path=batch/'mask_visual_reviews.json';previous=read(path) if path.exists() else []
    seen={(r['review_id'],r['view_index']) for r in previous}
    checked_pages={}
    for i in indices:
        r=entries[i];v=r['view'];key=(r['review_id'],r['view_index'])
        if key in seen:raise ValueError('A direct mask decision already exists; use a versioned correction receipt')
        assert valid_segment(v)
        page=index['pages'][(i-1)//6]
        if page['path'] not in checked_pages:
            assert sha(page['path'])==page['sha256'];checked_pages[page['path']]=page
        passed=i not in rejections
        note=rejections.get(i) or notes.get(i) or '直接对照完整原始框上下文与实际透明输入：主体轮廓和可见结构保留，未见大块邻物混入；轻微边缘、纹理差异不阻塞。'
        category=r['category']
        if category=='movable_object.barrier':
            description='The exact road barrier in the real reference: preserve its observed body profile, colour, top notches, connectors, base and all openings.'
        elif category=='movable_object.trafficcone':
            description='The exact orange traffic cone with the observed reflective bands, markings and square base from the real reference.'
        else:
            description='The exact '+category.split('.')[-1]+' in the real reference: preserve its actual vehicle type, body proportions, paint, windows, wheel count, cargo structure and visible accessories.'
        previous.append(dict(review_id=r['review_id'],view_index=r['view_index'],scene=r['scene'],demo_id=r['demo_id'],
            instance_token=r['instance_token'],index=i,decision='accept_for_generation' if passed else 'defer_without_individual_repair',
            mask_decision='accept' if passed else 'reject',note=note,generation_category=category,description=description,
            rgba_sha256=v['sha256'],source_sha256=v['source_sha256'],mask_sha256=v['mask_sha256'],
            review_method='codex_direct_visual_no_qwen',review_evidence=page,
            native_actor_present=r['native_actor_present'],asset_action=r['asset_action'],insertion_ready=False,
            generation_ready=False,approval_scope='source_mask_only; asset dedup, native ownership and generation queue remain separate',
            additional_individual_repair_attempts=0))
    previous.sort(key=lambda r:r['index']);write(path,previous)
    summary=dict(updated=time.time(),reviewed=len(previous),mask_accepted=sum(r['mask_decision']=='accept' for r in previous),
        deferred=sum(r['mask_decision']=='reject' for r in previous),pending=len(entries)-len(previous),
        scenes_with_reviews=len({r['scene'] for r in previous}),
        accepted_asset_actions=dict(Counter(r['asset_action'] for r in previous if r['mask_decision']=='accept')),
        native_mapping_found_mask_accepted=sum(r['mask_decision']=='accept' and r['native_actor_present'] is True for r in previous),
        index=dict(path=str(index_path),sha256=sha(index_path)),reviews=dict(path=str(path),sha256=sha(path)),
        qwen_used=False,retained_times_assigned=False,automatic_generation_approval=False)
    write(batch/'mask_review_progress.json',summary)
    return summary
