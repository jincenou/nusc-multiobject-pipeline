"""Reuse preserved baked human frames at original supported exposure times.

Raw arrays remain in the exported reference camera space. Historical world
poses therefore compose with inverse(native_to_reference_camera) exactly once.
No root subtraction, cycle, speed retiming or endpoint extrapolation is used.
"""
import hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

def sha(path):
 digest=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):digest.update(chunk)
 return digest.hexdigest()

def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2)+'\n')

def similarity(matrix):
 m=np.asarray(matrix,dtype=float)
 if m.shape!=(4,4) or not np.isfinite(m).all() or not np.allclose(m[3],[0,0,0,1],atol=1e-8):raise ValueError('Invalid human transform')
 s=np.cbrt(np.linalg.det(m[:3,:3]));r=m[:3,:3]/s
 if s<=0 or not np.allclose(r.T@r,np.eye(3),atol=2e-5):raise ValueError('Expected positive uniform human transform')
 return s,r

def interpolate_alignment(rows,timestamp_us,reference_from_native,frame_count):
 times=np.asarray([r['timestamp_us'] for r in rows],dtype=np.int64)
 if len(times)<2 or np.any(np.diff(times)<=0):raise ValueError('Require distinct ordered alignment observations')
 if not times[0]<=timestamp_us<=times[-1]:raise ValueError('Exposure outside historical alignment interval')
 hi=min(max(int(np.searchsorted(times,timestamp_us)),1),len(times)-1);lo=hi-1
 f=(int(timestamp_us)-int(times[lo]))/(int(times[hi])-int(times[lo]))
 a,b=[np.asarray(rows[i]['world_from_native'],dtype=float) for i in [lo,hi]]
 sa,ra=similarity(a);sb,rb=similarity(b);world=np.eye(4)
 world[:3,:3]=Slerp([0,1],Rotation.from_matrix([ra,rb]))([f]).as_matrix()[0]*((1-f)*sa+f*sb)
 world[:3,3]=(1-f)*a[:3,3]+f*b[:3,3]
 slot=(1-f)*rows[lo]['asset_frame']+f*rows[hi]['asset_frame']
 if not math.isfinite(slot) or not 0<=slot<=frame_count-1:raise ValueError('Exposure outside baked action interval')
 ref=np.asarray(reference_from_native,dtype=float);similarity(ref)
 return world@np.linalg.inv(ref),float(slot)

def build_binding(package,journal,receipt,prior_records,output):
 package,journal,receipt,prior_records=map(Path,[package,journal,receipt,prior_records])
 meta=json.loads((package/'asset.json').read_text());records=json.loads(journal.read_text())['records']
 record=next(r for r in records if r['id']==meta['id']);commit=json.loads(receipt.read_text())
 current_library=json.loads((package.parent/'library.json').read_text())
 excluded={r['id'] for r in current_library.get('excluded_assets',[])}
 if meta['id'] in excluded or meta.get('skip_insertion') or record.get('excluded_reason') or commit.get('excluded_reason'):raise ValueError('Human excluded from insertion')
 if not commit.get('roundtrip_exact') or not commit.get('committed'):raise ValueError('Unverified compaction receipt')
 payload=package/meta['payload'];digest=sha(payload)
 if digest!=commit['runtime_sha256']:raise ValueError('Current baked payload differs from exact compaction receipt')
 selection=record['manifest']['provenance']['selection'];identity=selection['instance_token'];camera=selection['camera'];asset_id=record['manifest']['obj_id']
 with prior_records.open() as f:
  rows=[r for line in f if (r:=json.loads(line)).get('asset_id')==asset_id and r.get('instance_token')==identity and r['camera']==camera]
 rows.sort(key=lambda r:r['timestamp_us']);frames=record['manifest']['frame_count'];fps=record['manifest']['fps']
 if len(rows)<2 or len({r['timestamp_us'] for r in rows})!=len(rows):raise ValueError('No unique supported historical human track')
 if any(b['asset_frame']<=a['asset_frame'] for a,b in zip(rows,rows[1:])):raise ValueError('Non-monotonic historical action clock')
 with np.load(payload,allow_pickle=False) as z:
  if len(z['timestamps'])!=frames or not np.allclose(z['timestamps']-z['timestamps'][0],np.arange(frames)/fps,atol=1e-8):raise ValueError('Preserved animation clock mismatch')
 ext=record['manifest']['extension']
 if ext.get('coordinate_frame')!='reference_view00_cv_camera_x_right_y_down_z_forward':raise ValueError('Unsupported preserved coordinate frame')
 ref=record['insertion']['native_to_reference_camera'];similarity(ref)
 binding=dict(format='baked_human_same_instance_v1',asset=str(package),asset_id=asset_id,instance_token=identity,scene=selection['scene'],primary_camera=camera,
  runtime=str(payload),runtime_sha256=digest,metadata_sha256=sha(package/'asset.json'),frame_count=frames,fps=fps,reference_from_native=ref,
  alignment=[{k:r[k] for k in ['timestamp_us','sample_data_token','camera','asset_frame','world_from_native']} for r in rows],
  evidence=dict(journal=str(journal),journal_sha256=sha(journal),compaction_receipt=str(receipt),receipt_sha256=sha(receipt),prior_records=str(prior_records),prior_records_sha256=sha(prior_records)),
  policy='Once-only baked position/SPD covariance interpolation; original historical action clock; no root subtraction or extrapolation',
  quality_approved=False,limitation='Baked interpolation is not the removed continuous Grid4D network; source geometry and metric registration remain estimates; insertion review required')
 write(output,binding);return binding

def export(plan_path,output,hasim):
 from probe_native import hasim_modules
 hasim_modules(Path(hasim))
 from hasim.shared.assets.library_v2 import LibraryAsset,load_asset
 from hasim.shared.assets.library_cloud import interpolate_covariances
 plan_path,output=Path(plan_path),Path(output);plan=json.loads(plan_path.read_text());link=plan['baked_human_binding']
 if sha(link['path'])!=link['sha256']:raise ValueError('Baked human binding changed')
 binding=json.loads(Path(link['path']).read_text());package=Path(binding['asset']);meta=json.loads((package/'asset.json').read_text())
 if binding['instance_token']!=plan['instance_token'] or sha(binding['runtime'])!=binding['runtime_sha256'] or sha(package/'asset.json')!=binding['metadata_sha256']:raise ValueError('Baked asset identity or payload changed')
 runtime=load_asset(LibraryAsset(meta['id'],'human','human',Path(binding['runtime']),meta));arrays=runtime.arrays
 output.mkdir(parents=True,exist_ok=True);records=[];degree=int(round(math.sqrt(arrays['sh'].shape[1])-1))
 for row in plan['rows']:
  transform,slot=interpolate_alignment(binding['alignment'],row['timestamp_us'],binding['reference_from_native'],binding['frame_count'])
  if abs(row['asset_frame']-slot)>1e-7 or not np.allclose(transform,row['world_from_native'],atol=1e-7):raise ValueError('Plan does not match original human exposure alignment')
  lo=int(math.floor(slot));hi=min(lo+1,binding['frame_count']-1);f=slot-lo
  quats,scales=interpolate_covariances(arrays['frame_quaternions'][lo],arrays['frame_scales'][lo],arrays['frame_quaternions'][hi],arrays['frame_scales'][hi],f)
  means=(1-f)*arrays['frame_xyz'][lo]+f*arrays['frame_xyz'][hi]
  path=output/(row['camera']+'.npz');np.savez(path,means=means,quats=quats,scales=scales,opacities=arrays['opacities'],sh=arrays['sh'],world_from_native=transform)
  records.append(dict(camera=row['camera'],timestamp_us=row['timestamp_us'],asset_frame=slot,path=str(path.resolve()),sha256=sha(path),gaussians=len(means),sh_degree=degree,
   baked_frames=[lo,hi],interpolation_fraction=f,pose_space='exported_reference_camera',root_subtractions=0,looping=False))
 write(output/'manifest.json',dict(plan_sha256=sha(plan_path),runtime_source_hashes={'runtime.npz':binding['runtime_sha256']},baked_binding_sha256=link['sha256'],rows=records,quality_approved=False))
 return records
