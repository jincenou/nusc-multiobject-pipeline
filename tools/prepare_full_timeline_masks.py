"""Prepare the existing SAM pipeline from directly reviewed full-timeline sources.

Asset availability never filters this source-first mask work. Per-time visual
membership and global short-clip allocation remain separate, explicit stages.
"""
import argparse
from collections import Counter
import copy
from functools import lru_cache
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,reserve
from tools.raw_source_candidate_policy import size_rejection,reviewed_rejection
from tools.vehicle_source_scale_policy import vehicle_scale_block
from tools.real_instance_identity import POLICY_PATH as IDENTITY_POLICY


def prepare(cohort,output):
    cohort,output=Path(cohort).resolve(),Path(output).resolve()
    reserve(output)
    summary=read(cohort/'summary.json')
    assert sha(summary['identity_aliases']['path'])==summary['identity_aliases']['sha256']
    assert Path(summary['identity_aliases']['path']).resolve()==IDENTITY_POLICY.resolve()
    scope=read(summary['scope']['path']) if isinstance(summary['scope'],dict) else read(summary['scope'])
    scope=set(scope['scenes'])
    assert len(scope)==50
    root=cohort.parent.parent
    contract=read(root.parent.parent/'execution_contract.json')
    excluded={r if isinstance(r,str) else r['scene'] for r in contract['excluded_scenes']}
    assert not scope & excluded
    proposals=read(cohort/'center_proposals.json')
    eligible_physical={t for p in proposals for t in p['physical_instances']}
    all_rows=read(cohort/'source_cohort.json')
    selected,held=[],[]
    digest=lru_cache(None)(sha)
    reviews={}
    for row in all_rows:
        if row['source_origin']!='additional_full_timeline_source_review':continue
        if row['physical_instance_token'] not in eligible_physical:
            held.append(dict(scene=row['scene'],instance_token=row['instance_token'],
                reason='No >=3 nonhuman source-admitted center proposal yet; retain source candidate for possible human joint membership'))
            continue
        ev=row['source_review_evidence']
        assert digest(ev['path'])==ev['sha256']
        if ev['path'] not in reviews:reviews[ev['path']]=read(ev['path'])
        reviewed=reviews[ev['path']]
        assert reviewed['method']=='codex_direct_visual_review_no_qwen'
        decision=next(d for d in reviewed['decisions'] if d['instance_token']==row['instance_token'])
        assert decision['decision']=='accept_source_pending_mask_dedup_and_binding'
        view=row['selected_view']
        assert view['sample_data_token']==decision['selected_observation']['selected_view']['sample_data_token']
        assert view['bbox_xyxy']==decision['selected_observation']['selected_view']['bbox_xyxy']
        assert digest(view['source'])==view['source_sha256']==decision['selected_observation']['source_sha256']
        assert row['scene'] in scope and not row['category'].startswith('human.')
        assert not size_rejection(row['category'],view['bbox_xyxy'])
        assert not reviewed_rejection(row['scene'],row['instance_token'],view['sample_token'],view['sample_data_token'])
        assert not vehicle_scale_block(root,row['instance_token'],row['category'],view['size_wlh_m'])
        result=copy.deepcopy(row)
        result.update(source_views=[copy.deepcopy(view)],generation_ready=False,insertion_ready=False,
            retained_times_assigned=False,mask_review_pending=True,
            candidate_proposal_ids=[p['proposal_id'] for p in proposals if row['physical_instance_token'] in p['physical_instances']],
            source_cohort=dict(path=str(cohort/'source_cohort.json'),sha256=digest(cohort/'source_cohort.json')))
        selected.append(result)
    assert len({r['instance_token'] for r in selected})==len(selected)
    path=output/'selected.json'
    if path.exists() and read(path)!=selected:
        raise ValueError('An existing prepared mask batch is immutable; use a new version')
    write(path,selected)
    for shard in range(8):write(output/f'gpu{shard}/sources.json',selected[shard::8])
    write(output/'held_source_candidates.json',held)
    manifest=dict(source_cohort=dict(path=str(cohort/'source_cohort.json'),sha256=digest(cohort/'source_cohort.json')),
        center_proposals=dict(path=str(cohort/'center_proposals.json'),sha256=digest(cohort/'center_proposals.json')),
        selected=dict(path=str(path),sha256=sha(path)),objects=len(selected),scenes=len({r['scene'] for r in selected}),
        physical_instances=len({r['physical_instance_token'] for r in selected}),asset_actions=dict(Counter(r['asset_action'] for r in selected)),
        source_only_without_multiobject_center_yet=len(held),source_masks_only=True,automatic_generation_approval=False,
        generation_started=False,retained_times_assigned=False,sampling_default_hz=None,minimum_free_gib=5,
        source_quality_precedes_asset_lookup=True,qwen_used=False,
        prepare_command=['tools/prepare_supplement_batch.py','--batch',str(output),'--segmentation-only','--gpus','0','1','2','3','4','5',
            '--segmentation-cache',str(root.parent/'sam_cache')])
    write(output/'input_package.json',manifest)
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(prepare(a.cohort,a.output))
