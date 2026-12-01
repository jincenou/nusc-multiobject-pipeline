"""Record direct per-time source visibility without claiming final membership."""
from collections import Counter
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha


def record(cohort,scene,decisions):
    cohort=Path(cohort).resolve()
    packets={(p['scene'],p['review_id']):p for p in read(cohort/'temporal_review/packets.json')}
    output=cohort/'temporal_review/member_reviews.json'
    previous=read(output) if output.exists() else dict(reviews=[])
    known={(r['scene'],r['review_id']) for r in previous['reviews']}
    for cid,decision in decisions.items():
        if (scene,cid) in known:raise ValueError('Reviewed packet is immutable')
        ref=packets[(scene,cid)]
        assert sha(ref['packet'])==ref['sha256']
        packet=read(ref['packet'])
        assert sha(packet['captures_source'])==packet['captures_sha256']
        panels={Path(p['path']).name:p for p in packet['panels']}
        viewed=[panels[n] for n in decision['viewed_panels']]
        assert all(sha(p['path'])==p['sha256'] for p in viewed)
        assert {n for n in panels if n.startswith('members_')} <= set(decision['viewed_panels'])
        for p,h in packet['source_hashes'].items():assert sha(p)==h
        assert len(decision['reject'])==len(packet['frames'])
        frames=[]
        for i,f in enumerate(packet['frames']):
            rejection=decision['reject'][i]
            assert set(rejection) <= {m['display_id'] for m in f['members']}
            rows=[]
            for member in f['members']:
                display=member['display_id'];reason=rejection.get(display)
                rows.append(dict(instance_token=member['instance_token'],physical_instance_token=member['physical_instance_token'],
                    display_id=display,category=member['category'],source_visible_acceptable=reason is None,
                    reason=reason or '直接检查该真实曝光裁剪：整体轮廓可辨，有足够有效可见区域；轻微边缘和纹理差异不阻塞。',
                    reviewed_view=member['selected_view'],source_sha256=sha(member['selected_view']['source'])))
            frames.append(dict(index=i,capture_group_key=f['capture_group_key'],timestamp_us=f['anchor_timestamp_us'],exposures=f['exposures'],
                proposed_members_reviewed=rows,
                source_visible_accepted_instances=[r['instance_token'] for r in rows if r['source_visible_acceptable']],
                pending_human_instances=f['pending_human_instances'],source_admitted_without_full_exposure_support=f['source_admitted_without_full_exposure_support'],
                final_membership_ready=False,retained=False))
        center=next(f for f in frames if f['capture_group_key']==packet['proposal']['center_capture_group_key'])
        previous['reviews'].append(dict(scene=scene,review_id=cid,packet=dict(path=ref['packet'],sha256=ref['sha256']),
            viewed_panels=viewed,frames=frames,center_source_visible_accepted_count=len(center['source_visible_accepted_instances']),
            capture_quality_note=decision['note'],continuity_followup=decision.get('continuity_followup',[]),
            method='Codex direct member crop review at every proposed time plus middle six-camera context; no Qwen',
            complete_six_camera_temporal_membership_approved=False,sampling_validated=False,
            retained_times_assigned=False,asset_generation_approved=False))
    flat=[f for r in previous['reviews'] for f in r['frames']]
    previous['summary']=dict(updated=time.time(),reviewed_packets=len(previous['reviews']),scenes=len({r['scene'] for r in previous['reviews']}),
        reviewed_proposed_captures=len(flat),object_time_proposals_reviewed=sum(len(f['proposed_members_reviewed']) for f in flat),
        source_visible_acceptances=sum(len(f['source_visible_accepted_instances']) for f in flat),
        source_visible_rejections=sum(sum(not r['source_visible_acceptable'] for r in f['proposed_members_reviewed']) for f in flat),
        centers_with_at_least_three_source_visible_instances=sum(r['center_source_visible_accepted_count']>=3 for r in previous['reviews']),
        centers_with_at_least_two_source_visible_instances=sum(r['center_source_visible_accepted_count']>=2 for r in previous['reviews']),
        final_membership_approved=False,retained_times_assigned=False)
    write(output,previous)
    return previous['summary']
