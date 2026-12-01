"""Freeze all visually screened novel rigid candidates for continuous preparation."""
import argparse,collections,hashlib,json
from pathlib import Path

def tokens(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key=='instance_token' and isinstance(item,str):yield item
            else:yield from tokens(item)
    elif isinstance(value,list):
        for item in value:yield from tokens(item)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1];run=root/'experiments/full_frame_20261124';base=run/'asset_supplement'
    read=lambda p:json.loads(p.read_text())
    exclusions=[base/'all_222/review_v1/existing_assets.json',base/'all_222/review_v1/dedup_proposals.json',base/'all_222/legacy_tracks_v1/records.json',base/'pilot_v1/generation/generation.json']
    exclusions+=list(base.glob('batch_*/selected.json'))
    excluded=set()
    for f in exclusions:excluded.update(tokens(read(f)))
    from supplement_library_dedup import library_index
    live_index,live_evidence=library_index();excluded.update(live_index)
    reviews={r['instance_token']:r for r in read(base/'all_222/review_v1/source_visual_reviews.json')}
    selected=[];counts=collections.Counter()
    for r in read(base/'all_222/review_v1/scene_review_candidates.json'):
        if r['kind']=='human':continue
        rev=reviews.get(r['instance_token'],{})
        if r['instance_token'] in excluded:counts['existing_or_plausible_duplicate']+=1;continue
        if rev.get('decision') not in ['candidate','conditional']:continue
        view=rev['source_view']
        source_sha=hashlib.sha256(Path(view['source']).read_bytes()).hexdigest()
        reviewed_sha=rev.get('evidence',{}).get('source_sha256')
        if reviewed_sha and source_sha!=reviewed_sha:raise ValueError('Reviewed image changed')
        ck=list((run/'models'/r['scene']).glob('**/step-*.ckpt'))
        r=dict(r,selected_view=view,source_review_status='accepted_for_segmentation_pilot',source_review_note=rev['reason'],
            source_review_decision=rev['decision'],source_sha256=source_sha,checkpoint=str(max(ck)) if ck else None,
            dedup_status='no_confirmed_or_plausible_legacy_duplicate_after_multiframe_screen',
            ownership_status='pending_checkpoint_probe' if ck and r['native_actor_expected_from_current_parser'] else 'pending_registration_or_training',
            generation_status='pending_mask_and_ownership_review',insertion_review_status='not_started')
        selected.append(r)
    selected.sort(key=lambda r:(r['ownership_status']!='pending_checkpoint_probe',r['source_review_decision']!='candidate',r['scene'],r['review_id']))
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    (out/'selected.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
    for gpu in range(8):
        folder=out/f'gpu{gpu}';folder.mkdir(exist_ok=True)
        (folder/'sources.json').write_text(json.dumps(selected[gpu::8],ensure_ascii=False,indent=2)+'\n')
    summary=dict(candidates=len(selected),scenes=len({r['scene'] for r in selected}),
        categories=dict(collections.Counter(r['category'] for r in selected)),
        ownership=dict(collections.Counter(r['ownership_status'] for r in selected)),
        source_decisions=dict(collections.Counter(r['source_review_decision'] for r in selected)),
        excluded=dict(counts),policy='Source-screened preparation pool; mask review and native ownership required before generation. Existing legacy records retained.',
        exclusion_inputs=[dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in exclusions])
    summary['live_library_deduplication']=live_evidence
    (out/'backlog_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
