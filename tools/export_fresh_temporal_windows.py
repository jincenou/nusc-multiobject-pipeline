"""CPU-only training references for real fresh captures; no new images or contracts."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,sha,capture_identity,write
from tools.capture_queue_revocation import revoked_queue
from tools.real_instance_identity import canonical_instance


def ref(path):return dict(path=str(path),sha256=sha(path))


def window_partition(frames,max_frames=10,max_gap_us=1000000):
    if not 1<=max_frames<=10 or max_gap_us<=0:raise ValueError('Invalid real-window limits')
    if len({f['capture_id'] for f in frames})!=len(frames):raise ValueError('Duplicate physical capture')
    windows=[];current=[]
    for frame in sorted(frames,key=lambda f:(f['scene'],f['split'],f['timestamp_us'],f['capture_id'])):
        if current:
            previous=current[-1];delta=frame['timestamp_us']-previous['timestamp_us']
            compatible=(previous['scene']==frame['scene'] and previous['split']==frame['split']
                and previous['sequence_key']==frame['sequence_key'] and 0<delta<=max_gap_us
                and all(frame['camera_timestamps_us'][c]>previous['camera_timestamps_us'][c]
                        for c in previous['camera_timestamps_us']))
            if len(current)==max_frames or not compatible:windows.append(current);current=[]
        current.append(frame)
    if current:windows.append(current)
    return windows


def build(fresh,dataset,output,max_frames=10,max_gap_us=1000000):
    fresh,dataset,output=map(lambda p:Path(p).resolve(),[fresh,dataset,output])
    assert not output.exists(),'Training export snapshots are immutable'
    group_path=dataset/'metadata/groups.jsonl';groups=[json.loads(s) for s in group_path.read_text().splitlines()]
    contracts={}
    for queue_path in sorted(fresh.glob('joint*/queue.json')):
        if revoked_queue(queue_path):continue
        for job in read(queue_path)['jobs']:
            assert sha(job['spec'])==job['spec_sha256']
            spec=read(job['spec']);contract=spec['temporal_contract']
            for frame in contract['captures']:
                key=capture_identity(frame);assert key not in contracts
                contracts[key]=dict(frame=frame,spec=spec,spec_ref=ref(job['spec']),clip_id=contract['clip_id'])
    frames=[];asset_by_physical={};plan_cache={};checked_paths=set();excluded=0
    for group in groups:
        key=capture_identity(dict(scene=group['scene'],exposures=group['views']))
        if key not in contracts:excluded+=1;continue
        original=contracts[key];source=original['frame'];spec=original['spec']
        tokens=sorted(group['members']);assert len(tokens)>=2 and set(tokens)==set(source['members'])
        assert all(m['kind']=='rigid' for m in group['members'].values())
        assert sha(dataset/group['audit'])==group['audit_sha256']
        views=group['views'];assert len(views)==len({v['camera'] for v in views})==6
        exposure_set={(v['camera'],v['sample_data_token'],v['timestamp_us']) for v in views}
        assert exposure_set=={(v['camera'],v['sample_data_token'],v['timestamp_us']) for v in source['exposures']}
        members=[];signature=[]
        for token in tokens:
            metadata=group['members'][token];path=dataset/metadata['plan']
            if str(path) not in plan_cache:
                assert sha(path)==metadata['plan_sha256'];plan_cache[str(path)]=read(path)
            assert path.stem==metadata['plan_sha256'],'Published pose plan must be content-addressed'
            plan=plan_cache[str(path)]
            assert plan['instance_token']==token
            identity=plan['source_observation']['production_identity']
            assert identity['status']=='matched' and identity['native_id']==f"nuscenes:{group['scene']}:{token}"
            assert '__fresh_singleframe_20261130' in plan['asset_id']
            physical=canonical_instance(token)
            assert asset_by_physical.setdefault(physical,plan['asset_id'])==plan['asset_id'],'Physical object has duplicate assets'
            assert {(r['camera'],r['sample_data_token'],r['timestamp_us']) for r in plan['rows']}==exposure_set
            for row in plan['rows']:
                matrix=row['world_from_native']
                assert len(matrix)==4 and all(len(x)==4 and all(math.isfinite(v) for v in x) for x in matrix)
            members.append(dict(instance_token=token,physical_instance_token=physical,asset_id=plan['asset_id'],
                                plan=ref(path),motion_manifest_sha256=metadata['motion_sha256']))
            signature.append([physical,plan['asset_id'],plan['asset'],plan['uniform_scale'],plan.get('registration')])
        camera_views=[]
        for view in sorted(views,key=lambda v:v['camera']):
            assert view['scene']==group['scene'] and view['split']==group['split']
            files={}
            for role in ['input','gt','target','mask']:
                item=view['files'][role];path=dataset/item['path']
                if str(path) not in checked_paths:assert path.is_file();checked_paths.add(str(path))
                files[role]=dict(path=str(path),sha256=item['sha256'])
            camera_views.append(dict(camera=view['camera'],sample_data_token=view['sample_data_token'],
                timestamp_us=view['timestamp_us'],exposure_id=view['exposure_id'],files=files))
        sequence_key=json.dumps([group['scene'],group['split'],spec['captures'],signature],sort_keys=True)
        frames.append(dict(capture_id=key,group_id=group['group_id'],scene=group['scene'],split=group['split'],
            timestamp_us=source['timestamp_us'],camera_timestamps_us={v['camera']:v['timestamp_us'] for v in camera_views},
            members=members,camera_views=camera_views,original_clip_id=original['clip_id'],
            original_input_spec=original['spec_ref'],native_capture_cache=spec['captures'],sequence_key=sequence_key))
    chunks=window_partition(frames,max_frames,max_gap_us);windows=[]
    for chunk in chunks:
        first=chunk[0];ids=[f['group_id'] for f in chunk]
        windows.append(dict(window_id=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            scene=first['scene'],split=first['split'],length=len(chunk),group_ids=ids,
            instance_tokens=[m['instance_token'] for m in first['members']],
            timestamps_us=[f['timestamp_us'] for f in chunk],
            time_gaps_us=[b['timestamp_us']-a['timestamp_us'] for a,b in zip(chunk,chunk[1:])],
            camera_time_gaps_us={c:[b['camera_timestamps_us'][c]-a['camera_timestamps_us'][c] for a,b in zip(chunk,chunk[1:])]
                                for c in first['camera_timestamps_us']},
            native_capture_cache=first['native_capture_cache'],original_clip_ids=[f['original_clip_id'] for f in chunk]))
    assigned=[g for w in windows for g in w['group_ids']]
    assert len(assigned)==len(set(assigned))==len(frames)
    output.mkdir(parents=True)
    def lines(path,rows):path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
    lines(output/'frames.jsonl', [{k:v for k,v in f.items() if k!='sequence_key'} for f in frames])
    lines(output/'windows_1_to_10.jsonl',windows)
    lines(output/'sequences_2_to_10.jsonl',[w for w in windows if w['length']>=2])
    result=dict(created=time.time(),dataset_version=str(dataset),groups_metadata=ref(group_path),
        fresh_singleframes=len(frames),excluded_historical_or_other_groups=excluded,physical_objects=len(asset_by_physical),
        windows=len(windows),window_lengths=dict(Counter(w['length'] for w in windows)),
        temporal_windows=sum(w['length']>=2 for w in windows),
        temporal_capture_references=sum(w['length'] for w in windows if w['length']>=2),
        split_frames=dict(Counter(f['split'] for f in frames)),maximum_frames=max_frames,maximum_anchor_gap_us=max_gap_us,
        duplicate_capture_references_within_partition=0,checked_pose_plan_files=len(plan_cache),
        checked_image_paths=len(checked_paths),image_bytes_rehashed=False,
        policy='Optional derived training windows. Full members, assets, scene model and split are fixed within each window; '
               'all six camera timestamps strictly advance. Real gaps are recorded; no interpolation, padding or looping. '
               'Original publication contracts and images remain unchanged. Input supervision is real GT; target is the unedited reconstruction reference.',
        cpu_only=True,new_assets_generated=0,new_images_rendered=0,goal_complete=False,
        files={p.name:ref(p) for p in output.glob('*.jsonl')})
    write(output/'summary.json',result)
    (output/'README.txt').write_text(
        f'CPU训练清单快照：{len(frames)}个本轮fresh刚体单帧，{len(windows)}个不重叠的1–10帧窗口。\n'
        f'其中{result["temporal_windows"]}个窗口有2–10个真实时刻。数据版本：{dataset}\n\n'
        'frames.jsonl：按group_id读取六相机input/gt/target/mask路径，以及真实曝光token、时间、对象身份和已保存的逐相机姿态plan。\n'
        'windows_1_to_10.jsonl：每个单帧恰好出现一次；同窗口成员、资产、场景模型和train/val一致。\n'
        'sequences_2_to_10.jsonl：上一个清单的时序子集；选择一个窗口清单使用，不要把两个清单拼接后重复采样。\n'
        f'相邻锚点最多相隔{max_gap_us/1e6:g}秒；任一相机曝光重复或时间不递增即拆段。实际间隔写入清单，未补帧、循环或插值。\n'
        '这是可选训练检索规则，不是新的数据准入门槛。每个原始完整组合都保留；原发布合同未被重新标注。\n'
        '主要监督为input→gt，target是未编辑重建参考。图像SHA沿用发布记录；本次核对文件存在性、身份、姿态和合同。\n'
        '本次仅CPU工作，没有生成资产、渲染或复制图像；完整50场景目标仍在执行。\n',encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['fresh','dataset','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--max-frames',type=int,default=10);p.add_argument('--max-gap-us',type=int,default=1000000)
    a=p.parse_args();r=build(a.fresh,a.dataset,a.output,a.max_frames,a.max_gap_us)
    print(json.dumps({k:v for k,v in r.items() if k not in ['files','policy']}))
