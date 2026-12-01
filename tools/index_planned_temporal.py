"""Index real-exposure sequences from plans; this does not approve or render data."""
import argparse,collections,hashlib,json
from pathlib import Path

def segments(rows,max_gap_us):
 ordered=sorted(rows,key=lambda r:r['timestamp_us']);out=[];current=[]
 for row in ordered:
  if current and row['timestamp_us']-current[-1]['timestamp_us']>max_gap_us:
   out.append(current);current=[]
  if current and row['timestamp_us']<=current[-1]['timestamp_us']:raise ValueError('Non-unique physical timestamp')
  current.append(row)
 if current:out.append(current)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);a=p.parse_args();tracks=collections.defaultdict(dict)
 for scene in sorted(a.root.glob('scene-*')):
  for path in sorted((scene/'plans').glob('*/plan.json')):
   plan=json.loads(path.read_text());identity=plan['instance_token'];asset=plan['asset_id']
   for row in plan['rows']:
    key=(scene.name,identity,asset,row['camera']);token=row['sample_data_token']
    view=dict(sample_data_token=token,timestamp_us=row['timestamp_us'],plan=str(path),group=plan['capture_group_key'])
    if token in tracks[key] and tracks[key][token]['timestamp_us']!=view['timestamp_us']:raise ValueError('Conflicting timestamp')
    tracks[key].setdefault(token,view)
 out=a.root/'temporal_plans';out.mkdir(exist_ok=True);seq=[];counts=collections.Counter();window_count=0
 with (out/'windows.jsonl').open('w') as windows:
  for key,views in sorted(tracks.items()):
   for part in segments(list(views.values()),200000):
    signature=json.dumps([key,[v['sample_data_token'] for v in part]],separators=(',',':'))
    sid=hashlib.sha256(signature.encode()).hexdigest()[:24]
    seq.append(dict(sequence_id=sid,scene=key[0],instance_token=key[1],asset_id=key[2],camera=key[3],observations=part))
    for length in [3,5,9]:
     for stride in [1,2,4]:
      for start in range(max(0,len(part)-(length-1)*stride)):
       windows.write(json.dumps(dict(sequence_id=sid,start=start,length=length,stride=stride,status='planned_not_rendered_or_quality_approved'))+'\n');counts[f'length_{length}_stride_{stride}']+=1;window_count+=1
 (out/'sequences.json').write_text(json.dumps(dict(status='planned_not_rendered_or_quality_approved',max_gap_us=200000,axes='Each sequence is one physical camera, scene, instance and asset version',sequences=seq),indent=2)+'\n')
 summary=dict(status='planned_not_rendered_or_quality_approved',scenes=len({k[0] for k in tracks}),instances=len({k[1] for k in tracks}),physical_camera_tracks=len(tracks),sequences=len(seq),unique_track_observations=sum(len(v) for v in tracks.values()),windows=window_count,window_counts=dict(counts),window_overlap_expected=True,windows_are_not_independent_pairs=True,quality_approved=False)
 (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary))
if __name__=='__main__':main()
