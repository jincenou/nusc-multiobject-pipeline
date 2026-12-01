"""Replay the existing human intake gates across the fixed 50 full timelines.

Only metadata support and raw visual packets are prepared. A person is never
admitted without subsequent identity, tracked masks and pose/motion evidence.
No upstream ranking, five-person scene cap, VLM or generation is invoked.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.audit_raw_human_intake import audit_member, upstream, HUMAN_ROOT
from tools.build_raw_multiobject_demo import load_scene, font
from tools.source_screening_state import read,write,sha,reserve


def audit(root,output):
    from PIL import Image,ImageDraw,ImageOps
    root,output=Path(root).resolve(),Path(output).resolve()
    reserve(output);output.mkdir(parents=True,exist_ok=True)
    intake=upstream();rows=[];scenes=[]
    code_sha=sha(Path(__file__))
    intake_sha=sha(HUMAN_ROOT/'intake.py')
    adapter_sha=sha(Path(__file__).with_name('audit_raw_human_intake.py'))
    for name in read(root/'batch50/scope.json')['scenes']:
        reserve(output)
        rawpath=root/'full_timelines/scenes'/name/'raw_full_timeline.json.gz'
        raw=json.loads(gzip.decompress(rawpath.read_bytes()))
        people=[r for r in raw['instances'] if r['category'].startswith('human.')]
        signature=dict(raw_scan_sha256=sha(rawpath),intake_sha256=intake_sha,adapter_sha256=adapter_sha,code_sha256=code_sha)
        dest=output/'scenes'/name; receipt=dest/'audit.json'
        if receipt.is_file() and read(receipt).get('signature')==signature:
            result=read(receipt)
            assert all(sha(p['path'])==p['sha256'] for r in result['items'] for p in r.get('panels',[]))
        else:
            scene=load_scene(name);items=[]
            for i,person in enumerate(people):
                token=person['instance_token']
                best=max(person['observations'],key=lambda o:o['selected_view']['score'])
                capture=next(c for c in raw['captures'] if c['capture_group_key']==best['capture_group_key'])
                times=[e['timestamp_us'] for e in capture['exposures']]
                row=audit_member(scene,dict(instance_token=token,category=person['category'],demo_id=f'H{i+1:03d}'),[min(times),max(times)],intake)
                row.update(category=person['category'],reference_capture_group_key=capture['capture_group_key'],panels=[],
                           specialized_input_approved=False,retained_times_assigned=False)
                window=row['best_supporting_window'] or row['best_other_window']
                if window:
                    # Actual native frames over the supported interval, including
                    # both ends. Display only; the full support stays in JSON.
                    obs=window['observations']
                    chosen=[obs[round(j*(len(obs)-1)/6)] for j in range(7)]
                    canvas=Image.new('RGB',(7*230,440),'#18232c');draw=ImageDraw.Draw(canvas)
                    draw.text((10,6),f'{name} {row["demo_id"]} {window["camera"]} | source only / identity, masks and motion PENDING',font=font(18),fill='white')
                    sources=[]
                    for j,o in enumerate(chosen):
                        box=o['bbox_xyxy'];image=Image.open(o['image_path']).convert('RGB')
                        cropbox=[max(0,int(box[0])-12),max(0,int(box[1])-12),min(image.width,int(box[2])+12),min(image.height,int(box[3])+12)]
                        crop=ImageOps.contain(image.crop(cropbox),(222,350))
                        canvas.paste(crop,(j*230+(230-crop.width)//2,45+(350-crop.height)//2))
                        draw.text((j*230+5,402),f'{o["timestamp_s"]-obs[0]["timestamp_s"]:+.2f}s',font=font(17),fill='white')
                        sources.append(dict(path=o['image_path'],sha256=sha(o['image_path']),sample_data_token=o['sample_data_token'],
                                            timestamp_s=o['timestamp_s'],crop_box_xyxy=cropbox))
                    dest.mkdir(parents=True,exist_ok=True);panel=dest/(row['demo_id']+'.jpg');canvas.save(panel,quality=94)
                    row['panels']=[dict(path=str(panel),sha256=sha(panel),sources=sources)]
                    row['status']='pending_direct_human_sequence_review_then_specialized_inputs'
                else:
                    row['status']='no_historical_intake_support_window'
                items.append(row)
            result=dict(scene=name,signature=signature,items=items)
            write(receipt,result)
        rows.extend(result['items'])
        scenes.append(dict(scene=name,human_raw_candidates=len(result['items']),metadata_supported=sum(bool(r['best_supporting_window'] or r['best_other_window']) for r in result['items']),
                           receipt=str(receipt),receipt_sha256=sha(receipt)))
        print(name,scenes[-1]['human_raw_candidates'],scenes[-1]['metadata_supported'],flush=True)
    summary=dict(scenes=scenes,raw_human_candidates=len(rows),statuses=dict(Counter(r['status'] for r in rows)),
                 approved_humans=0,retained_times_assigned=False,minimum_actual_support_seconds=2.4,
                 minimum_native_exposures=25,maximum_camera_gap_seconds=.15,
                 source_support_is_not_retained_dataset_times=True,historical_per_scene_person_cap_applied=False,qwen_used=False)
    write(output/'summary.json',summary)
    return {k:v for k,v in summary.items() if k!='scenes'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(audit(a.root,a.output),ensure_ascii=False))
