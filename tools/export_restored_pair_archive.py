"""Export requested restoration pairs in the existing portable dataset layout."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from capture_groups import CAMERAS
from tools.publish_production_dataset import exposure_key, add_unique
from tools.index_object_visibility import build as build_visibility


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def build(root,destination):
    root=root.resolve();destination=destination.resolve()
    archive=destination.with_suffix('.zip')
    staging=destination.with_name(destination.name+'.staging')
    if any(p.exists() for p in [destination,staging,archive,archive.with_suffix('.zip.partial')]):
        raise ValueError('Use a new export destination; existing datasets are immutable')
    destination.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(destination.parent).free/2**30<6:
        raise RuntimeError('Insufficient capacity above the 5 GiB reserve')
    staging.mkdir()
    unique={};groups=[];image_hashes={};sources=[];plans={};visibility_rows=[]
    def copy(source,relative,expected=None):
        source=Path(source);target=staging/relative
        digest=sha(source)
        if expected is not None and digest!=expected:
            raise ValueError('Source checksum mismatch: '+str(source))
        if target.exists():
            if sha(target)!=digest:
                raise ValueError('Conflicting export path: '+relative)
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
            if sha(target)!=digest:
                raise ValueError('Export checksum mismatch: '+relative)
        return dict(path=relative,sha256=digest)
    for scene in ['scene-0012','scene-1004']:
        folder=root/'pair_restoration/scenes'/scene
        if read(folder/'full/status.json')['state']!='finished_candidates':
            raise ValueError('Source rendering has not finished')
        diagnostics=read(folder/'pair_integrity.json')
        diagnostic_by_sha={x['audit_sha256']:x['status'] for x in diagnostics['results']}
        manifest=read(folder/'manifest.json')
        for bundle in manifest['bundles']:
            for member in bundle['members']:
                plans[sha(member['plan'])]=(Path(member['plan']),member['kind'])
        paths=sorted((folder/'full/groups').glob('*/audit.json'))
        if len(paths)!=10:
            raise ValueError('Expected all ten generated groups for '+scene)
        for path in paths:
            audit=read(path);digest=sha(path);gid=path.parent.name
            if audit['scene']!=scene or len(audit['views'])!=6 or {v['camera'] for v in audit['views']}!=set(CAMERAS):
                raise ValueError('Incomplete or wrong six-camera group')
            if audit['split']!=('val' if scene=='scene-0012' else 'train'):
                raise ValueError('Unexpected official split')
            group=dict(group_id=gid,scene=scene,split=audit['split'],instance_tokens=audit['instance_tokens'],
                audit=f'metadata/audits/{gid}.json',audit_sha256=digest,
                locality_diagnostic=diagnostic_by_sha[digest],visual_review_scope='user_requested_restoration_export',
                temporal=audit['recipe'].get('temporal'),supervision=audit['supervision'],views=[],members={},auxiliary_masks={})
            copy(path,group['audit'],digest)
            visibility=build_visibility(audit,path)
            visibility['audit']=group['audit'];visibility_rows.append(visibility)
            group['visibility']={k:visibility[k] for k in ['same_instance_multiview','multiview_instances','multi_object',
                'visible_instances','multi_object_cameras','minimum_visible_pixels','same_camera_does_not_imply_mutual_occlusion']}
            group['object_visibility_evidence']=group['audit']
            for token,member in audit['recipe']['members'].items():
                plan,kind=plans[member['plan_sha256']]
                rel=f"metadata/plans/{member['plan_sha256']}.json"
                copy(plan,rel,member['plan_sha256'])
                group['members'][token]=dict(kind=kind,plan=rel,plan_sha256=member['plan_sha256'],motion_sha256=member['motion_sha256'])
            for view in sorted(audit['views'],key=lambda v:CAMERAS.index(v['camera'])):
                if (view['width'],view['height'])!=(1600,900) or view['restoration_max_error']!=0:
                    raise ValueError('Image geometry or scene restoration invariant failed')
                key=exposure_key(audit,view);eid=hashlib.sha256(key.encode()).hexdigest()[:32]
                row=dict(key=key,exposure_id=eid,scene=scene,split=audit['split'],instance_tokens=audit['instance_tokens'],
                    camera=view['camera'],sample_data_token=view['sample_data_token'],timestamp_us=view['timestamp_us'],
                    edited=view['files']['input']['sha256']!=view['files']['target']['sha256'],files={})
                for role,exported in [('input','input'),('target','target'),('gt','gt'),('alpha','mask')]:
                    entry=view['files'][role]
                    relative=f"{audit['split']}/{exported}/{eid}.png"
                    row['files'][exported]=copy(path.parent/entry['path'],relative,entry['sha256'])
                    image_hashes[relative]=entry['sha256']
                aux={}
                for role,entry in view['files'].items():
                    if role in ['input','target','gt','alpha','removed']:
                        continue
                    if Path(entry['path']).name!=entry['path']:
                        raise ValueError('Unsafe mask path')
                    aux[role]=copy(path.parent/entry['path'],f"metadata/masks/{gid}/{entry['path']}",entry['sha256'])
                group['auxiliary_masks'][view['camera']]=aux
                add_unique(unique,key,row);group['views'].append(row)
            group['anchor_timestamp_us']=next(v['timestamp_us'] for v in group['views'] if v['camera']=='CAM_FRONT')
            group['reference_timestamp_us']=min(v['timestamp_us'] for v in group['views'])
            groups.append(group);sources.append(dict(scene=scene,source_audit=str(path),sha256=digest))
        copy(folder/'clip_selection.json',f'metadata/evidence/{scene}_clip_selection.json')
        copy(folder/'pair_integrity.json',f'metadata/evidence/{scene}_pair_integrity.json')
    groups.sort(key=lambda g:(g['scene'],g['reference_timestamp_us'],g['group_id']))
    rows=sorted(unique.values(),key=lambda r:(r['split'],r['scene'],r['timestamp_us'],r['key']))
    for name,records in [('groups',groups),('exposures',rows),('edited_pairs',[r for r in rows if r['edited']]),('object_visibility',visibility_rows)]:
        (staging/f'metadata/{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    scenes=defaultdict(list);tracks=defaultdict(list)
    for group in groups:
        scenes[group['scene']].append(group)
    for row in rows:
        tracks[row['scene']+':'+','.join(sorted(row['instance_tokens']))+':'+row['camera']].append(row)
    sequences=[]
    for track,observations in sorted(tracks.items()):
        observations.sort(key=lambda r:r['timestamp_us']);current=[];previous=None
        for row in observations:
            if previous is not None and row['timestamp_us']-previous>200000:
                sequences.append(dict(track=track,exposure_ids=current));current=[]
            current.append(row['exposure_id']);previous=row['timestamp_us']
        if current:sequences.append(dict(track=track,exposure_ids=current))
    write(staging/'metadata/temporal_sequences.json',dict(max_gap_us=200000,sequences=sequences,
        scene_clips=[dict(scene=s,split=gg[0]['split'],group_ids=[g['group_id'] for g in gg],
            timestamps_us=[g['reference_timestamp_us'] for g in gg],reference_group_id=gg[len(gg)//2]['group_id']) for s,gg in scenes.items()]))
    summary=dict(version=destination.name,created=time.time(),state='standalone_user_requested_export',
        official_dataset_current_unchanged=True,groups=len(groups),group_camera_references=sum(len(g['views']) for g in groups),
        unique_exposure_pairs=len(rows),triplet_rgb_images=3*len(rows),masks=len(rows),
        scenes=len(scenes),instances=len({(g['scene'],t) for g in groups for t in g['instance_tokens']}),
        group_splits=dict(Counter(g['split'] for g in groups)),pair_splits=dict(Counter(r['split'] for r in rows)),
        edited_exposure_pairs=sum(r['edited'] for r in rows),image_geometry_hw=[900,1600],
        training_quality_certified=False,supervision='input -> gt; target retained as unedited reconstruction reference',
        background_policy='User requested recovery of these two low-quality reconstruction scenes.',
        auxiliary_masks='metadata/masks; meanings preserved by metadata/groups.jsonl',
        storage='Portable regular files; no symlinks and no external image dependencies')
    write(staging/'metadata/publication.json',summary)
    write(staging/'metadata/recipe.json',dict(combination_policy='all_eligible_once',max_unique_times_per_instance=10,
        source_root=str(root),source_audits=sources,source_artifacts_are_provenance_only=True))
    (staging/'README.txt').write_text(
        'scene-0012 / scene-1004 恢复数据集\n\n'
        f"2 个场景、2 件实际插入资产、20 组六相机时刻组、120 次相机引用；去重后 {len(rows)} 个相机曝光 pair。\n"
        '相邻六相机组可能复用同一个真实曝光；groups.jsonl 保留全部六路关系，图像文件按曝光去重。\n'
        'scene-0012 保留官方 val 划分，scene-1004 保留官方 train 划分，各 10 个时刻。\n\n'
        'train/ 与 val/ 下均有 input/、target/、gt/、mask/，四者使用相同文件名。\n'
        'input：同一真实实例资产原位回插图；gt：对应原始实拍，作为主要监督。\n'
        'target：未编辑重建图，仅为历史参考。mask：插入资产经遮挡后的 alpha，8 位 PNG，0..255；不是原对象分割或允许编辑区域。\n'
        '原对象 alpha、各实例 alpha、无场景遮挡 alpha、允许编辑区域分别在 metadata/masks/ 中。\n'
        '所有 PNG 均为原始 900×1600（高×宽），没有压缩为浏览缩略图。\n\n'
        'metadata/groups.jsonl：按场景和时间排序的完整六相机组，包含各路曝光时间、实例、资产与可见性关系。\n'
        'metadata/exposures.jsonl：唯一相机曝光 pair；edited_pairs.jsonl：实际有编辑的相机曝光。\n'
        'metadata/temporal_sequences.json：逐相机时序索引及场景片段；实际采样间隔并非恒定。\n'
        'metadata/plans/ 与 audits/ 保留原始配方证据，其中服务器路径仅用于溯源；加载本包图像不依赖这些外部路径。\n'
        'checksums.json 是包内文件 SHA256 清单。此包不包含权重、资产 PLY 或生成缓存。\n\n'
        '这两个场景按用户要求保留较差的重建背景；本次仅按既有格式导出，不宣称已通过全部最终质量审核，也未修改正式数据集 current。\n',encoding='utf-8')
    # Validate loader-facing references and image payloads before archiving.
    from PIL import Image
    for relative in image_hashes:
        with Image.open(staging/relative) as im:
            if im.size!=(1600,900):raise ValueError('Unexpected exported image size')
            im.verify()
    for group in groups:
        for entry in [dict(path=group['audit'],sha256=group['audit_sha256']),*group['members'].values()]:
            if 'plan' in entry:
                assert sha(staging/entry['plan'])==entry['plan_sha256']
            else:assert sha(staging/entry['path'])==entry['sha256']
    checksums={str(p.relative_to(staging)):sha(p) for p in sorted(staging.rglob('*')) if p.is_file()}
    write(staging/'checksums.json',checksums)
    staging.rename(destination)
    partial=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for path in sorted(destination.rglob('*')):
            if path.is_file():
                z.write(path,arcname=str(Path(destination.name)/path.relative_to(destination)))
    with zipfile.ZipFile(partial) as z:
        if z.testzip() is not None:
            raise ValueError('ZIP CRC verification failed')
        for entry in z.infolist():
            name=Path(entry.filename)
            if name.is_absolute() or '..' in name.parts or stat.S_ISLNK(entry.external_attr>>16):
                raise ValueError('Nonportable archive member')
        zipped=set(z.namelist())
        expected={str(Path(destination.name)/p) for p in checksums}|{destination.name+'/checksums.json'}
        if zipped!=expected:raise ValueError('Incomplete archive')
    partial.rename(archive)
    archive_sha=sha(archive)
    archive.with_suffix('.zip.sha256').write_text(archive_sha+'  '+archive.name+'\n')
    result=dict(archive=str(archive),archive_bytes=archive.stat().st_size,sha256=archive_sha,
        directory=str(destination),files=len(checksums)+1,zip_crc_verified=True,summary=summary)
    write(destination.parent/(destination.name+'_export_receipt.json'),result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.root,a.output)
