"""Export reusable CPU-only task ledgers and training file indices, without GPU work."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,capture_identity
from tools.numbered_snapshots import latest_numbered_file


def link(path):return dict(path=str(path),sha256=sha(path))


def table(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(row.get(k),ensure_ascii=False,separators=(',',':'))
                if isinstance(row.get(k),(dict,list)) else row.get(k,'') for k in fields})


def build(fresh,coverage,index,output):
    assert not output.exists(),'CPU delivery snapshots are immutable'
    summary=read(coverage/'summary.json');selection=read(index/'summary.json')
    assert not summary['integrity_errors'] and summary['source_input_stage_complete']
    version=Path(summary['current_dataset_version']);assert selection['dataset']==str(version)
    assert sha(version/'metadata/groups.jsonl')==selection['groups_sha256']
    for name in ['objects','captures']:
        assert sha(summary[name]['path'])==summary[name]['sha256']
    objects=json.loads(gzip.decompress(Path(summary['objects']['path']).read_bytes()))['objects']
    captures=json.loads(gzip.decompress(Path(summary['captures']['path']).read_bytes()))['captures']
    groups=[json.loads(s) for s in (version/'metadata/groups.jsonl').read_text().splitlines()]
    exposures=[json.loads(s) for s in (version/'metadata/exposures.jsonl').read_text().splitlines()]
    selectors={r['group_id']:r for r in map(json.loads,(index/'groups.jsonl').read_text().splitlines())}
    inputs_path=fresh/'full_scope_input_package01/ready_inputs.jsonl'
    inputs={r['physical_instance_token']:r for r in map(json.loads,inputs_path.read_text().splitlines())}
    by_capture={r['capture_id']:r for r in captures}
    assert len(objects)==len({r['physical_instance_token'] for r in objects})==2282
    assert len(captures)==len(by_capture)==10708 and len(inputs)==1077
    assert len(groups)==summary['actual_published_captures']==len(selectors)
    object_rows=[]
    for row in objects:
        token=row['physical_instance_token'];route=row.get('generation_input') or {}
        object_rows.append(dict(physical_instance_token=token,scenes=sorted({v['scene'] for v in row['official_bindings']}),
            categories=row['categories'],source_stage=row['source_stage'],execution_stage=row['execution_stage'],
            native_supported_captures=row['native_supported_captures'],generation_batch=route.get('batch'),
            input_route=inputs.get(token,{}).get('asset_routes'),package=row.get('package'),
            source_disposition=row.get('original_source_disposition')))
    pending_stages={'missing_generation_route','waiting_native_binding','waiting_geometry_or_packaging',
                    'generation_reserved_or_running','generation_not_started'}
    pending=[r for r in object_rows if r['execution_stage'] in pending_stages]
    assert len(pending)==summary['remaining_object_execution']
    capture_rows=[]
    for row in captures:
        q=row.get('queue') or {};pub=row.get('publication') or {}
        capture_rows.append(dict(capture_id=row['capture_id'],scene=row['scene'],timestamp_us=row['timestamp_us'],
            stage=row['stage'],pending_members=row['pending_members'],usable_members=row['usable_members'],
            reasons=row['member_exclusion_or_pending_reasons'],queue=q.get('queue'),group_id=pub.get('group_id')))
    group_rows=[];exposure_groups=defaultdict(list);capture_keys=[];fresh_count=0
    for g in groups:
        key=capture_identity(dict(scene=g['scene'],exposures=g['views']));capture_keys.append(key)
        assert key in by_capture and len(g['views'])==6
        fresh_group=bool(by_capture[key].get('queue'));fresh_count+=fresh_group
        kinds=sorted({m['kind'] for m in g['members'].values()})
        if fresh_group:assert kinds==['rigid'] and len(g['members'])>=2
        s=selectors[g['group_id']]['selectors'];window=g.get('retained_window') or {}
        group_rows.append(dict(group_id=g['group_id'],capture_id=key,scene=g['scene'],split=g['split'],
            current_fresh_cohort=fresh_group,member_kinds=kinds,instance_tokens=g['instance_tokens'],
            clip_id=window.get('clip_id'),episode_id=window.get('episode_id'),
            same_instance_multiview_100px=s['100']['same_instance_multiview'],
            same_camera_multi_object_100px=s['100']['same_camera_multi_object'],
            same_camera_multi_object_1000px=s['1000']['same_camera_multi_object'],
            audit_sha256=g['audit_sha256']))
        for v in g['views']:exposure_groups[v['exposure_id']].append(g['group_id'])
    assert len(capture_keys)==len(set(capture_keys))
    exposure_rows=[]
    for e in exposures:
        assert e['exposure_id'] in exposure_groups
        row={k:e[k] for k in ['exposure_id','scene','split','camera','sample_data_token','timestamp_us']}
        row['group_ids']=exposure_groups[e['exposure_id']]
        for role in ['input','target','gt','mask']:
            item=e['files'][role];path=version/item['path'];assert path.is_file()
            row[role+'_path']=str(path);row[role+'_sha256']=item['sha256']
        exposure_rows.append(row)
    assert len(exposure_rows)==len({r['exposure_id'] for r in exposure_rows})
    assert set(exposure_groups)=={r['exposure_id'] for r in exposure_rows}
    output.mkdir(parents=True)
    object_fields=list(object_rows[0]);capture_fields=list(capture_rows[0])
    table(output/'objects.csv',object_rows,object_fields)
    table(output/'pending_objects.csv',pending,object_fields)
    table(output/'captures.csv',capture_rows,capture_fields)
    table(output/'published_groups.csv',group_rows,list(group_rows[0]))
    table(output/'published_exposures.csv',exposure_rows,list(exposure_rows[0]))
    table(output/'scenes.csv',summary['scenes'],list(summary['scenes'][0]))
    files={p.name:link(p) for p in sorted(output.glob('*.csv'))}
    result=dict(created=time.time(),execution='CPU only; no model initialization or GPU task submission',
        dataset_version=str(version),fixed_scenes=50,physical_objects=2282,physical_captures=10708,
        ready_input_routes=len(inputs),published_groups=len(groups),current_fresh_groups=fresh_count,
        historical_or_other_groups=len(groups)-fresh_count,published_exposure_records=len(exposures),
        unique_raw_exposures=len({(e['scene'],e['camera'],e['sample_data_token']) for e in exposures}),
        pending_objects=len(pending),remaining_captures=summary['remaining_capture_execution'],
        object_stages=summary['object_execution_stages'],capture_stages=summary['capture_execution_stages'],
        existing_input_package=link(fresh/'full_scope_input_package01/summary.json'),ready_inputs=link(inputs_path),
        coverage=link(coverage/'summary.json'),training_selectors=link(index/'summary.json'),
        files=files,checked_identity_uniqueness=True,checked_exposure_file_existence=True,
        all_image_bytes_rehashed_in_this_export=False,goal_complete=False)
    if summary['remaining_object_execution']==0 and list(fresh.glob('object_outcome_ledger*/summary.json')):
        ledger=latest_numbered_file(fresh,'object_outcome_ledger','summary.json');outcomes=read(ledger)
        assert outcomes['stage_counts']==summary['object_execution_stages'],'Object outcome ledger needs a new snapshot'
        for key in ['object_records','holds_table']:
            assert sha(outcomes[key]['path'])==outcomes[key]['sha256']
        result['terminal_object_outcome_ledger']=link(ledger)
        result['object_hold_reasons']=outcomes['holds_table']
    write(output/'summary.json',result)
    (output/'REPORT.txt').write_text(
        'CPU批量整理交付包\n\n'
        f'固定50场景、2282个物理对象、10708个真实六相机时刻全部进入台账。1077份生成输入已有唯一正式路线。\n'
        f'本快照实际已发布{len(groups)}个时刻，其中本轮fresh {fresh_count}个、历史或其他{len(groups)-fresh_count}个；'
        f'{len(exposures)}条唯一曝光记录，{result["unique_raw_exposures"]}个唯一原始曝光。\n'
        f'仍需推进对象{len(pending)}个、时刻{summary["remaining_capture_execution"]}个；这些不是新增提交任务。\n\n'
        'objects.csv：逐物理对象的输入路线、生成/绑定阶段、原生支持和包路径。\n'
        'pending_objects.csv：现有队列尚未结束的对象，继续由原队列执行，不能据此重复生成。\n'
        'captures.csv：全部真实时刻的成员等待、排队、已发布或暂存状态。\n'
        'published_groups.csv：按场景、train/val、fresh身份、多视角/同相机多对象和真实片段检索。\n'
        'published_exposures.csv：可直接读取的input、gt、target、mask绝对路径与已有发布SHA256。\n'
        'scenes.csv：50场景逐场景汇总。完整时序索引复用'+str(index/'temporal_group_tracks.json')+'。\n\n'
        '训练主要监督为input→gt；target是未编辑的SplatAD参考。可见性选择器只用于检索，不改变准入或删除数据。\n'
        '本轮只做CPU元数据校验、身份和关联检查、路径存在性检查与表格导出；图像逐字节完整性沿用发布证据，没有新增人工视觉认证。\n'
        '完整生成输入包复用'+str(inputs_path)+'，没有复制图像或提交新GPU任务。\n'
        'full_scope_coverage05中旧生成批次的临时OOM统计已被后续快照纠正；joint33的512个错误合同已在发布前撤销，未来按真正终态重新准入。\n'
        '完整任务尚未完成；本包是有版本绑定的CPU交付快照。\n',encoding='utf-8')
    if 'terminal_object_outcome_ledger' in result:
        with (output/'REPORT.txt').open('a',encoding='utf-8') as handle:
            handle.write('\n全部对象的具体终态与暂存原因：'+result['terminal_object_outcome_ledger']['path']+'；逐对象原因CSV：'+result['object_hold_reasons']['path']+'。原生支持不足独立列出，不当作质量失败。\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['files','object_stages','capture_stages']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['fresh','coverage','index','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();build(*(getattr(a,n).resolve() for n in ['fresh','coverage','index','output']))
