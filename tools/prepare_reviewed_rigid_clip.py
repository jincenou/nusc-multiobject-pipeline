"""Bind a reviewed complete source membership to existing rigid assets and v9."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,reserve,validate_plan,capture_identity
from tools.real_instance_identity import canonical_instance
from tools.capture_execution_membership import effective_frames,validate_current_asset_holds


def prepare(spec_path, output, shared_cpu=None):
    spec_path,output=Path(spec_path).resolve(),Path(output).resolve()
    spec=read(spec_path); review=read(spec['source_review']['path'])
    validate_current_asset_holds(spec)
    assert sha(spec['source_review']['path'])==spec['source_review']['sha256']
    assert review['source_membership_review_complete'] is True
    assert sha(review['index'])==review['index_sha256']
    index=read(review['index'])
    assert all(sha(p)==h for p,h in index['source_hashes'].items())
    assert all(sha(p['path'])==p['sha256'] for p in review['viewed_panels'])
    frames=effective_frames(review); assert 1<=len(frames)<=10
    tokens={t for f in frames for t in f['source_qualified_instances']}
    raw_categories={m['instance_token']:m['category'] for f in index['frames'] for m in f['members']}
    assert tokens <= set(raw_categories), 'Selected member has no raw source evidence'
    assert all(not raw_categories[t].startswith('human.') for t in tokens), 'Human member must use the separate human workflow'
    if review.get('source_track_policy'):
        link=review['source_track_policy']
        assert sha(link['path'])==link['sha256']
        assert read(link['path'])['active_source_track']=='rigid'
    assets={a['instance_token']:a for a in spec['assets']}
    assert tokens==set(assets), 'Every reviewed member requires a bound asset'
    ledger=read(spec['retained_times_ledger'])
    contract = spec.get('temporal_contract')
    if contract is not None:
        assert contract['temporal_contract_version']==2
        reviewed={capture_identity(dict(scene=review['scene'],**f)):f for f in frames}
        assert len(reviewed)==len(frames)==len(contract['captures'])
        for f in contract['captures']:
            source=reviewed[capture_identity(f)]
            assert f['timestamp_us']==source['timestamp_us']
            assert f['exposures']==source['exposures']
            assert set(f['members'])==set(source['source_qualified_instances'])
        assert contract['instance_categories']=={t:raw_categories[t] for t in tokens}
        existing = next((c for c in ledger['clips'] if c['clip_id']==contract['clip_id']),None)
        if existing is not None:
            assert all(existing.get(k)==v for k,v in contract.items()), 'Allocated window contract changed'
            validate_plan(ledger['clips'])
        else:
            validate_plan(ledger['clips']+[contract])
    else:
        allocated={canonical_instance(t) for c in ledger['clips'] for f in c['captures'] for t in f['members']}
        assert not allocated & {canonical_instance(t) for t in tokens}, 'Instance already assigned to another short process'
    assert len({canonical_instance(t) for t in tokens})==len(tokens)
    for a in assets.values():
        assert sha(a['placement_review']['path'])==a['placement_review']['sha256']
        package=read(a['package']);assert package['provenance']['instance_token']==a['instance_token']
        assert package['provenance']['scene_id']==review['scene']
        assert sha(a['prior_plan'])==a['prior_plan_sha256']
        assert sha(Path(a['prior_motion'])/'manifest.json')==a['prior_motion_manifest_sha256']
    output.mkdir(parents=True,exist_ok=True); reserve(output)
    run=ROOT/'experiments/full_frame_20261124'
    env=dict(os.environ,PYTHONPATH=str(run/'source')+':'+str(ROOT)+':'+str(ROOT/'tools'),
             MPLCONFIGDIR=str(run/'mpl_cache'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    bundles=[]; pending=[]
    for i,frame in enumerate(frames):
        members=[]
        for token in frame['source_qualified_instances']:
            a=assets[token];folder=output/'plans'/f'F{i:02d}'/token;folder.mkdir(parents=True,exist_ok=True)
            plan_path=folder/'plan.json';motion=folder/'motion'
            if plan_path.exists() and (motion/'manifest.json').exists():
                saved=read(plan_path)
                assert saved['instance_token']==token and saved['capture_group_key']==frame['capture_group_key']
                assert read(motion/'manifest.json')['plan_sha256']==sha(plan_path)
            else:
                command=['--asset',str(Path(a['package']).parent/'canonical.ply'),
                    '--captures',spec['captures'],'--output',str(folder),'--group-key',frame['capture_group_key'],
                    '--reuse-motion',a['prior_motion'],'--plyfile-module',spec['plyfile_module']]
                if read(a['prior_plan']).get('registration'):command+=['--registration',a['prior_plan']]
                pending.append(command)
            members.append(dict(kind='rigid',plan=str(plan_path),motion=str(motion),temporary_motion=False))
        bundles.append(dict(members=members))
        print('prepared',i,len(members),flush=True)
    if pending:
        requests=output/'prepare_requests.json';write(requests,pending)
        reserve(output)
        if shared_cpu is None:
            with (output/'prepare_batch.log').open('a') as log:
                subprocess.run([sys.executable,str(ROOT/'tools/prepare_rigid_pilot.py'),'--batch-requests',str(requests)],
                    cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        else:
            # Optional CPU-only prefill shares immutable capture/actor tables
            # across frozen jobs. Ordinary CLI preparation retains its path.
            import torch
            from tools.prepare_rigid_pilot import prepare_one,parser
            assert not torch.cuda.is_initialized()
            for command in pending:prepare_one(parser().parse_args(command),shared_cpu)
            assert not torch.cuda.is_initialized()
    for frame,bundle in zip(frames,bundles):
        for member in bundle['members']:
            plan=read(member['plan'])
            assert {(x['camera'],x['sample_data_token'],x['timestamp_us']) for x in plan['rows']}=={(x['camera'],x['sample_data_token'],x['timestamp_us']) for x in frame['exposures']}
    manifest=dict(scene=review['scene'],captures=spec['captures'],raw=spec['raw'],combination_policy='all_eligible_once',bundles=bundles,
        source_review=spec['source_review'],asset_input_spec=dict(path=str(spec_path),sha256=sha(spec_path)),
        purpose='Complete source-qualified joint short clip; review actual renders before global retention and publication',final_training_group=False)
    if contract is not None:
        manifest['temporal_contract']=contract
    target=output/'manifest.json'
    if target.exists():assert read(target)==manifest, 'Rendered manifest is immutable'
    else:write(target,manifest)
    queue=dict(renderer='render_object_subsets_v9.py',minimum_free_gib=5,minimum_free_gpu_mib=30000,
        jobs=[dict(scene=review['scene'],manifest=str(target),gpu=spec['gpu'],requested_assets=len(tokens),groups=len(frames))],
        mode='complete_source_reviewed_joint_clip_pending_render_review')
    if contract is not None:
        queue.update(build_review_panels=False,mode='complete_rigid_joint_clip_save_completed_outputs')
    write(output/'queue.json',queue)
    return dict(captures=len(frames),instances=len(tokens),manifest=str(target),queue=str(output/'queue.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();print(prepare(a.spec,a.output))
