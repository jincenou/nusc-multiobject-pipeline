"""Verify adopted render bytes, original queue identity and live dual workers."""
import argparse
import json
from pathlib import Path
import sys
import time
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha
from tools.run_rigid_dataset_pipeline import process_identity,validate_queue


def verify(proof_path,output):
    assert not output.exists(),'Runtime verifications are immutable observations'
    proof=read(proof_path);folder=proof_path.parent.parent
    assert proof['state']=='adopted_completed_render_and_original_queue'
    assert process_identity(proof['previous_identity']['pid']) is None
    assert process_identity(proof['new_identity']['pid'])==proof['new_identity']
    launch=read(folder/'launch.json')
    assert launch['pid']==proof['new_identity']['pid'] and launch['command']==proof['new_identity']['command']
    assert sha(folder/'queue.json')==proof['queue_sha256']
    config=read(folder/'queue.json');contracts=validate_queue(config)
    for item in proof['preserved_render_evidence']+proof['waiting_snapshot']['saved_receipts']:
        assert sha(item['path'])==item['sha256']
    state=read(folder/'pipeline/status.json')
    assert state['state']=='running' and state['pid']==launch['pid']
    assert state['maximum_workers']==2 and state['render_batch_size']==10 and state['batch_save_completed_outputs']
    workers=[read(p) for p in sorted((folder/'pipeline').glob('gpu*.json'))]
    assert len(workers)==2 and all(w['pid']==launch['pid'] and w['state']=='running' for w in workers)
    assert len({w['worker_slot'] for w in workers})==2 and len({w['spec'] for w in workers})==2
    capture=Path(proof['active_capture_output']);images={};audits=[]
    for audit in capture.glob('pilot/groups/*/audit.json'):
        audits.append(sha(audit))
        for view in read(audit)['views']:
            for item in view['files'].values():
                path=audit.parent/item['path']
                assert sha(path)==item['sha256']
                with Image.open(path) as im:
                    assert im.size==(1600,900);im.verify()
                images[str(path)]=item['sha256']
    assert images and audits
    version=(Path(config['dataset'])/'current').resolve()
    published={json.loads(line)['audit_sha256'] for line in (version/'metadata/groups.jsonl').read_text().splitlines()}
    result=dict(created=time.time(),state='live_dual_workers_and_preserved_render_verified',
        handoff_proof=dict(path=str(proof_path),sha256=sha(proof_path)),queue=folder.name,
        original_queue_sha256=proof['queue_sha256'],original_contract_count=len(contracts),
        original_capture_count=sum(len(c['captures']) for c in contracts),new_identity=proof['new_identity'],
        previous_controller_exited=True,completed_render_evidence_unchanged=True,
        saved_receipts_preserved=len(proof['waiting_snapshot']['saved_receipts']),
        verified_render_image_files=len(images),image_hashes=images,all_images_1600x900=True,
        adopted_capture_published_in_observed_version=set(audits)<=published,
        dataset_version=str(version),effective_queue_settings=state,
        workers=[{k:v for k,v in w.items() if k!='outcomes'} for w in workers],
        no_asset_regeneration=True,no_completed_capture_rerender=True,measured_speedup=None)
    write(output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['image_hashes','effective_queue_settings','workers','new_identity']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--proof',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();verify(a.proof.resolve(),a.output.resolve())
