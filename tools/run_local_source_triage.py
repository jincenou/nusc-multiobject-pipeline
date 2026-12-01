"""Batch local GPU triage suggestions; never modifies source/asset approvals.

The source-view-set classifier is a ranking proxy for temporal views. Its scores
are uncalibrated and temporal transfer is not validated. Every proposal remains
in the output, including low-score, unknown-category and already allocated ones.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from benchmark_source_screening import aggregate, sha, view_features
from source_track_policy import category_enabled


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare(root, out):
    import joblib
    import numpy as np
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    assert not (out/'queue.json').exists(), 'Preserve existing queue; use run to resume it'
    assert shutil.disk_usage(out.parent).free > 5.25*2**30
    research = root/'screening_research01'
    report = read(research/'report.json'); dataset_path = research/'dataset.json'
    assert sha(dataset_path) == report['dataset_sha256']
    dataset = read(dataset_path); train = dataset['rows']
    categories = sorted({r['category'] for r in train})
    observations = [o for r in train for o in r['observations']]
    feature_file = Path(report['feature_extraction']['path'])
    assert sha(feature_file) == report['feature_extraction']['sha256']
    emb = np.load(feature_file)['features']; assert len(emb) == len(observations)
    with ThreadPoolExecutor(max_workers=8) as pool:
        stats = list(pool.map(view_features, observations))
    x, at = [], 0
    for row in train:
        n = len(row['observations']); s = stats[at:at+n]; z = emb[at:at+n]; at += n
        x.append(np.r_[aggregate([a[0] for a in s]), [int(row['category']==c) for c in categories],
                       aggregate([a[1] for a in s]), z.mean(0), z.max(0)])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=2000, random_state=20261130))
    model.fit(x, [r['label'] for r in train])
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out/'ranking_model.joblib')
    packets_file = root/'cohort01/temporal_review/packets.json'
    reviews_file = root/'cohort01/temporal_review/member_reviews.json'
    reviews = read(reviews_file)
    done = {(r['scene'], r['review_id']) for r in reviews['reviews']}
    train_tokens = {r['instance_token'] for r in train}
    ledger = read(root/'retained_times_ledger.json')
    views, packets = {}, []
    for entry in read(packets_file):
        if (entry['scene'], entry['review_id']) in done:
            continue
        packet = read(entry['packet']); assert sha(entry['packet']) == entry['sha256']
        p = dict(scene=entry['scene'], review_id=entry['review_id'], packet=entry['packet'],
                 packet_sha256=entry['sha256'], panels=packet['panels'], frames=[])
        for fr in packet['frames']:
            frame = dict(capture_group_key=fr['capture_group_key'], timestamp_us=fr['anchor_timestamp_us'],
                         exposures=fr['exposures'], members=[])
            for m in fr['members']:
                if not category_enabled(m['category']):
                    continue
                ids = []
                for v in m.get('source_views') or [m['selected_view']]:
                    # Source hashes are bound by the previously frozen temporal packet.
                    expected = packet['source_hashes'].get(v['source'])
                    if not expected:
                        expected = sha(v['source'])
                    box = v['bbox_xyxy']
                    crop = [max(0, int(box[0])-12), max(0, int(box[1])-12),
                            min(1600, int(box[2])+12), min(900, int(box[3])+12)]
                    key = digest(dict(source_sha256=expected, crop_box=crop, bbox=box,
                        physical_instance_token=m['physical_instance_token'], transform='jpeg96_letterbox224_v1'))
                    row = dict(key=key, scene=entry['scene'], instance_token=m['instance_token'],
                        physical_instance_token=m['physical_instance_token'], category=m['category'],
                        selected_view=v, source_sha256=expected, crop_box=crop)
                    if key in views:
                        assert views[key]['source_sha256'] == expected and views[key]['crop_box']==crop
                    else:
                        views[key] = row
                    ids.append(key)
                frame['members'].append(dict(instance_token=m['instance_token'],
                    physical_instance_token=m['physical_instance_token'], category=m['category'],
                    display_id=m['display_id'], view_keys=sorted(set(ids)),
                    in_source_training_identities=m['instance_token'] in train_tokens,
                    retained_times_already_allocated=ledger['counts'].get(m['physical_instance_token'], 0)))
            p['frames'].append(frame)
        packets.append(p)
    ordered = sorted(views.values(), key=lambda r:(r['scene'], r['selected_view']['source'], r['key']))
    for gpu in range(8):
        write(out/'shards'/f'{gpu}.json', ordered[gpu::8])
    write(out/'packets.json', packets)
    weights = report['feature_extraction']['weights']; assert sha(weights)==report['feature_extraction']['weights_sha256']
    queue = dict(created=time.time(),root=str(root),mode='ranking_and_flags_only',production_approvals_enabled=False,
        qwen_enabled=False,gpus=list(range(8)),minimum_free_gib=5,minimum_free_gpu_mib=10000,
        categories=categories,weights=weights,weights_sha256=sha(weights),dino_repo=report['feature_extraction']['repo'],
        ranking_model_sha256=sha(out/'ranking_model.joblib'),script_sha256=sha(__file__),
        training_dataset_sha256=sha(dataset_path),validation_report=dict(path=str(research/'report.json'),sha256=sha(research/'report.json')),
        packets_source_sha256=sha(packets_file),existing_reviews_sha256=sha(reviews_file),
        packet_count=len(packets),unique_views=len(ordered),member_times=sum(len(fr['members']) for p in packets for fr in p['frames']),
        frames=sum(len(p['frames']) for p in packets),scenes=len({p['scene'] for p in packets}),
        packet_work_sha256=sha(out/'packets.json'),shards={str(i):sha(out/'shards'/f'{i}.json') for i in range(8)},
        limitations=['Temporal proxy scores are not calibrated or independently validated.',
            'Source training may include the same instance at different exposures; this is not a new accuracy evaluation.',
            'No candidate, frame or member is dropped based on model score.',
            'No complete-scene coverage or complete-membership approval is inferred from proposals.',
            'Human suitability requires the existing specialized sequence pipeline.'])
    write(out/'queue.json', queue)
    print(json.dumps({k:queue[k] for k in ['packet_count','unique_views','member_times','frames','scenes']}),flush=True)


def worker(out, gpu):
    import fcntl
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    import torch
    q=read(out/'queue.json'); folder=out/'workers'/str(gpu); folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    shard=out/'shards'/f'{gpu}.json';assert sha(shard)==q['shards'][str(gpu)]
    items=read(shard); output=folder/'features.npz';receipt=folder/'receipt.json'
    if receipt.exists():
        r=read(receipt);assert sha(output)==r['features_sha256'] and r['queue_sha256']==sha(out/'queue.json');return
    torch.set_num_threads(4); cv2.setNumThreads(1)
    assert sha(q['weights'])==q['weights_sha256']
    sys.path.insert(0,q['dino_repo']);from dinov2.hub.backbones import dinov2_vitl14_reg
    model=dinov2_vitl14_reg(pretrained=False)
    model.load_state_dict(torch.load(q['weights'],map_location='cpu',weights_only=True),strict=True)
    model.eval().cuda()
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    zs,gs,ps,keys=[],[],[],[];source_hashes={};start=time.time()
    with torch.inference_mode():
        for pos in range(0,len(items),32):
            if shutil.disk_usage(out).free < q['minimum_free_gib']*2**30:
                raise RuntimeError('Disk reserve reached; no production files changed')
            batch=[]
            for row in items[pos:pos+32]:
                v=row['selected_view'];source=v['source']
                if source not in source_hashes:source_hashes[source]=sha(source)
                assert source_hashes[source]==row['source_sha256']
                image=Image.open(source).convert('RGB').crop(row['crop_box'])
                buffer=BytesIO();image.save(buffer,format='JPEG',quality=96);payload=buffer.getvalue()
                gray=cv2.imdecode(np.frombuffer(payload,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
                dx,dy=cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1)
                hist=np.bincount(gray.ravel(),minlength=256).astype(float)/gray.size
                ps.append([gray.mean()/255,gray.std()/255,*list(np.percentile(gray,[5,25,50,75,95])/255),
                    (gray<20).mean(),(gray>235).mean(),np.log1p(cv2.Laplacian(gray,cv2.CV_32F).var()),
                    np.log1p(np.sqrt(dx*dx+dy*dy).mean()),float(-(hist[hist>0]*np.log(hist[hist>0])).sum())])
                x0,y0,x1,y1=v['bbox_xyxy'];w,h=x1-x0,y1-y0
                gs.append([np.log1p(w),np.log1p(h),np.log1p(w*h),w/max(h,1),v['in_frame_fraction'],
                    v['visibility_token'],np.log1p(v['distance_m']),*v['size_wlh_m']])
                im=ImageOps.pad(Image.open(BytesIO(payload)).convert('RGB'),(224,224),method=Image.Resampling.BICUBIC,color=(124,116,104))
                batch.append(np.asarray(im).transpose(2,0,1).copy());keys.append(row['key'])
            x=torch.from_numpy(np.stack(batch)).cuda().float()/255
            with torch.autocast('cuda',dtype=torch.bfloat16):z=model((x-mean)/std)
            zs.append(z.float().cpu().numpy())
            write(folder/'status.json',dict(pid=os.getpid(),gpu=gpu,state='extracting',completed=len(keys),total=len(items),updated=time.time()))
    np.savez_compressed(output,keys=np.array(keys),features=np.concatenate(zs),geometry=np.array(gs),pixels=np.array(ps))
    write(receipt,dict(state='finished',gpu=gpu,rows=len(keys),queue_sha256=sha(out/'queue.json'),
        features_sha256=sha(output),seconds=time.time()-start,verified_raw_source_files=len(source_hashes)))
    write(folder/'status.json',dict(pid=os.getpid(),gpu=gpu,state='finished',completed=len(keys),total=len(items),updated=time.time()))


def collect(out):
    import joblib
    import numpy as np
    q=read(out/'queue.json');assert sha(out/'ranking_model.joblib')==q['ranking_model_sha256']
    model=joblib.load(out/'ranking_model.joblib');features={}
    for gpu in q['gpus']:
        folder=out/'workers'/str(gpu);r=read(folder/'receipt.json')
        assert r['queue_sha256']==sha(out/'queue.json') and sha(folder/'features.npz')==r['features_sha256']
        data=np.load(folder/'features.npz')
        for i,key in enumerate(data['keys']):
            assert str(key) not in features
            features[str(key)]=(data['geometry'][i],data['pixels'][i],data['features'][i])
    assert len(features)==q['unique_views']
    assert sha(out/'packets.json')==q['packet_work_sha256']
    packets=read(out/'packets.json');ranking=[];objects=[]
    for packet in packets:
        per_instance={};center=packet['frames'][len(packet['frames'])//2]
        for frame in packet['frames']:
            for member in frame['members']:
                rows=[features[k] for k in member['view_keys']];category=member['category']
                flags=['source_view_model_temporal_transfer_unvalidated']
                if member['in_source_training_identities']:flags.append('same_identity_present_in_source_training')
                if member['retained_times_already_allocated']:flags.append('already_allocated_do_not_expand_automatically')
                score=None
                if category not in q['categories'] or category.startswith('human.'):
                    flags.append('specialized_review_required')
                else:
                    z=np.array([r[2] for r in rows]);x=np.r_[aggregate([r[0] for r in rows]),[int(category==c) for c in q['categories']],aggregate([r[1] for r in rows]),z.mean(0),z.max(0)]
                    score=float(model.predict_proba(x[None])[0,1])
                    if score<=.05:flags.append('low_source_quality_proxy')
                    if .2<score<.8:flags.append('ambiguous_source_quality_proxy')
                record=dict(scene=packet['scene'],review_id=packet['review_id'],capture_group_key=frame['capture_group_key'],
                    timestamp_us=frame['timestamp_us'],**member,source_quality_proxy_score=score,flags=flags,
                    decision='pending_existing_review',generation_approved=False)
                objects.append(record);per_instance.setdefault(member['physical_instance_token'],[]).append(record)
        changes=[]
        for token,rows in per_instance.items():
            values=[r['source_quality_proxy_score'] for r in rows if r['source_quality_proxy_score'] is not None]
            if values and max(values)-min(values)>.35:changes.append(token)
        center_rows=[o for o in objects if o['scene']==packet['scene'] and o['review_id']==packet['review_id'] and o['capture_group_key']==center['capture_group_key']]
        values=sorted([o['source_quality_proxy_score'] for o in center_rows if o['source_quality_proxy_score'] is not None],reverse=True)
        # Scheduling only: no object count, member subset or final time is selected.
        priority=float(np.mean(values[:3])) if values else 0
        ranking.append(dict(scene=packet['scene'],review_id=packet['review_id'],packet=packet['packet'],packet_sha256=packet['packet_sha256'],
            review_priority=priority,center_proposed_members=len(center_rows),frames=len(packet['frames']),
            temporal_proxy_change_instances=changes,panels=packet['panels'],status='pending_existing_review',all_proposals_preserved=True))
    ranking.sort(key=lambda r:(-r['review_priority'],r['scene'],r['review_id']))
    write(out/'object_time_suggestions.json',objects);write(out/'ranked_packets.json',ranking)
    assert len(objects)==q['member_times'] and len(ranking)==q['packet_count']
    summary=dict(updated=time.time(),state='finished_suggestions_only',packets=len(ranking),frames=q['frames'],member_times=len(objects),
        unique_views=len(features),scenes=q['scenes'],gpus=q['gpus'],production_approvals_emitted=0,
        candidate_drops=0,retained_times_assigned=0,queue_sha256=sha(out/'queue.json'),
        output_hashes={n:sha(out/n) for n in ['object_time_suggestions.json','ranked_packets.json']},limitations=q['limitations'])
    write(out/'summary.json',summary)
    lines=['本地 GPU 辅助筛选结果：仅排序与疑难标记，不自动批准、删除或分配时刻。',
        f"{len(ranking)} 个待审片段 / {q['frames']} 个时刻 / {len(objects)} 个对象时刻 / {len(features)} 个去重源视图。",
        '场景\t片段\t排序分数（非概率）\t中间提议成员数\t时序变化对象数\t原始审核包']
    for row in ranking:lines.append(f"{row['scene']}\t{row['review_id']}\t{row['review_priority']:.4f}\t{row['center_proposed_members']}\t{len(row['temporal_proxy_change_instances'])}\t{row['packet']}")
    (out/'ranking.tsv').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def run(out):
    q=read(out/'queue.json');children=[]
    for gpu in q['gpus']:
        folder=out/'workers'/str(gpu);folder.mkdir(parents=True,exist_ok=True)
        if (folder/'receipt.json').exists():continue
        while True:
            free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if free>=q['minimum_free_gpu_mib'] and shutil.disk_usage(out).free>q['minimum_free_gib']*2**30:break
            write(out/'controller_status.json',dict(state='waiting_capacity',gpu=gpu,pid=os.getpid(),updated=time.time()));time.sleep(15)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='4',XFORMERS_DISABLED='1')
        log=(folder/'run.log').open('a')
        child=subprocess.Popen([sys.executable,'-B',__file__,'worker','--output',str(out),'--gpu',str(gpu)],env=env,stdout=log,stderr=subprocess.STDOUT)
        log.close();children.append((gpu,child))
        write(out/'controller_status.json',dict(state='running',pid=os.getpid(),workers=[dict(gpu=g,pid=p.pid) for g,p in children],updated=time.time()))
    codes=[dict(gpu=g,returncode=p.wait()) for g,p in children]
    if any(r['returncode'] for r in codes):
        write(out/'controller_status.json',dict(state='worker_failed',pid=os.getpid(),results=codes,updated=time.time()));raise RuntimeError('Inspect failed worker; successful shards are reusable')
    collect(out)
    write(out/'controller_status.json',dict(state='finished',pid=os.getpid(),results=codes,updated=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','worker','collect'])
    p.add_argument('--root',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int)
    a=p.parse_args();a.output=a.output.resolve()
    if a.action=='prepare':prepare(a.root.resolve(),a.output)
    elif a.action=='worker':worker(a.output,a.gpu)
    elif a.action=='run':run(a.output)
    else:collect(a.output)
