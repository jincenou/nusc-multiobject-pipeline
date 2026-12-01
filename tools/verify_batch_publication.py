"""Verify a materialized shared publication and its original capture contracts."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,capture_identity
from tools.save_completed_rigid_clip import link


def verify(queue_path,baseline_path,output,batch_path=None):
    from PIL import Image
    queue_path,baseline_path,output=[Path(p).resolve() for p in (queue_path,baseline_path,output)]
    if output.exists(): raise ValueError('Verification observations are immutable')
    queue=read(queue_path);jobs=queue['jobs']
    if batch_path is not None:
        batch_path=Path(batch_path).resolve()
        jobs=[j for j in jobs if (Path(j['output'])/'pipeline_status.json').exists()
            and read(Path(j['output'])/'pipeline_status.json').get('shared_render_batch')==str(batch_path)]
    if not jobs:raise ValueError('No original jobs belong to the requested batch')
    folders=[Path(j['output']) for j in jobs]
    receipts=[read(f/'save_receipt.json') for f in folders]
    references={r['publication']['path'] for r in receipts}
    assert len(references)==1 and all(r.get('shared_publication') for r in receipts)
    for r in receipts: assert sha(r['publication']['path'])==r['publication']['sha256']
    publication_path=Path(next(iter(references)));publication=read(publication_path)
    assert sha(publication['publication']['path'])==publication['publication']['sha256']
    assert publication['new_groups']==len(jobs)
    version=Path(publication['dataset_version'])
    rows=[json.loads(s) for s in (version/'metadata/groups.jsonl').read_text().splitlines()]
    captures={capture_identity(dict(scene=g['scene'],exposures=g['views'])):g for g in rows}
    assert len(captures)==len(rows)
    assert {Path(r['path']).parent for r in publication['clip_refs']}==set(folders)
    for ref in publication['clip_refs']: assert sha(ref['path'])==ref['sha256']
    baseline=read(baseline_path);base_ref=baseline['groups']
    assert sha(base_ref['path'])==base_ref['sha256']
    old={json.loads(s)['group_id'] for s in Path(base_ref['path']).read_text().splitlines()}
    assert old <= {g['group_id'] for g in rows}
    selected=[];files={};exposures=set()
    for job,folder in zip(jobs,folders):
        assert sha(job['spec'])==job['spec_sha256']
        spec=read(job['spec']);contract=spec['temporal_contract'];retained=read(folder/'retained_clip.json')
        assert len(contract['captures'])==1
        assert all(retained[k]==v for k,v in contract.items())
        for k in ['render_completion','output_integrity']:
            assert sha(retained[k]['path'])==retained[k]['sha256']
        integrity=read(retained['output_integrity']['path'])
        assert len(integrity['results'])==1
        assert integrity['results'][0]['status']=='final_input_evidence_pass_pending_visual_review'
        frame=contract['captures'][0];group=captures[capture_identity(frame)]
        assert set(group['instance_tokens'])==set(frame['members'])
        signature=lambda rr:sorted((r['camera'],r['sample_data_token'],r['timestamp_us']) for r in rr)
        assert signature(group['views'])==signature(frame['exposures']) and len(group['views'])==6
        assert all(m['kind']=='rigid' for m in group['members'].values())
        for view in group['views']:
            exposures.add(view['key'])
            for file in view['files'].values():
                path=version/file['path']
                if path in files: assert files[path]==file['sha256']
                else:
                    assert sha(path)==file['sha256']
                    with Image.open(path) as im: assert im.size==(1600,900);im.verify()
                    files[path]=file['sha256']
        selected.append(group['group_id'])
    current=Path(queue['dataset'])/'current'
    current_groups={json.loads(s)['group_id'] for s in (current/'metadata/groups.jsonl').read_text().splitlines()}
    assert {g['group_id'] for g in rows}<=current_groups
    batches={read(f/'pipeline_status.json')['shared_render_batch'] for f in folders}
    assert len(batches)==1
    batch=Path(next(iter(batches)));batch_receipt=read(batch/'batch_receipt.json')
    assert batch_receipt['successful_complete_captures']==len(jobs) and batch_receipt['model_loads']==1
    outcome=read(batch/'save_evidence/outcome.json');assert not outcome['deferred']
    report=dict(created=time.time(),state='independent_captures_published_together_and_verified',
        queue=link(queue_path),baseline=link(baseline_path),publication=link(publication_path),
        dataset_version=str(version),batch=str(batch),groups=len(jobs),group_ids=selected,
        unique_exposure_pairs=len(exposures),verified_primary_image_files=len(files),all_new_image_sha256_match=True,
        all_new_images_1600x900=True,original_contracts_and_members_preserved=True,baseline_groups_preserved=len(old),
        single_integrity_audit=True,single_publication=True,model_loads=1,
        rendering_and_prepare_seconds=batch_receipt['finished']-batch_receipt['started'],
        cpu_audit_lock_wait_and_publication_seconds=outcome['finished']-batch_receipt['finished'],
        physical_object_regeneration=False,new_visual_review_performed=False)
    write(output,report);return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['queue','baseline','output']:parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--batch',type=Path)
    args=parser.parse_args();print(json.dumps(verify(args.queue,args.baseline,args.output,args.batch)))
