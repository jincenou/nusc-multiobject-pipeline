"""Compare rigid bottom placement with nearby real LiDAR surface evidence.

This is a diagnostic. A dominant local plane is not a semantic road label, and
the canonical Gaussian-centre percentile is not an exact tire contact surface.
No scene, asset, registration or dataset is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path


def local_plane(points, threshold=.08):
    import numpy as np
    if len(points)<30:return None
    design=np.column_stack([points[:,:2],np.ones(len(points))]);z=points[:,2]
    rng=np.random.default_rng(0);best=None
    for _ in range(300):
        selected=rng.choice(len(points),3,replace=False)
        if abs(np.linalg.det(design[selected]))<1e-5:continue
        coefficients=np.linalg.solve(design[selected],z[selected])
        if np.linalg.norm(coefficients[:2])>.25:continue
        inliers=np.abs(design@coefficients-z)<threshold
        score=int(inliers.sum())
        if best is None or score>best[0]:best=(score,inliers)
    if best is None or best[0]<30:return None
    inliers=best[1]
    for _ in range(3):
        coefficients=np.linalg.lstsq(design[inliers],z[inliers],rcond=None)[0]
        inliers=np.abs(design@coefficients-z)<threshold
        if inliers.sum()<30:return None
    if np.linalg.norm(coefficients[:2])>.25:return None
    return coefficients,inliers,np.abs(design@coefficients-z)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plans',type=Path,nargs='+',required=True)
    p.add_argument('--captures',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sweep-window-ms',type=int,default=0,help='Optionally aggregate static surface returns within at most +/-100 ms')
    a=p.parse_args()
    if not 0<=a.sweep_window_ms<=100:raise ValueError('Use 0 to 100 ms for this local surface diagnostic')
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from nerfstudio.model_components.dynamic_actors import DynamicActors
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    torch.set_num_threads(4)
    cache=torch.load(a.captures,map_location='cpu',weights_only=False);meta=cache['result']
    first=Path(cache['images'][0]);capture=next(r for r in cache['rows'].values() if Path(r['filename']).name==first.name)
    raw=Path(str(first)[:-len(capture['filename'])])
    tables={name:{r['token']:r for r in json.loads((raw/'v1.0-trainval'/(name+'.json')).read_text())} for name in ['sample_data','sensor','calibrated_sensor','ego_pose']}
    lidar=[r for r in tables['sample_data'].values() if tables['sensor'][tables['calibrated_sensor'][r['calibrated_sensor_token']]['sensor_token']]['channel']=='LIDAR_TOP']
    saved=torch.load(meta['checkpoint'],map_location='cpu',weights_only=False)['pipeline']
    dynamic=DynamicActors.__new__(DynamicActors);torch.nn.Module.__init__(dynamic)
    for key,value in saved.items():
        if key.startswith('_model.dynamic_actors.'):dynamic.register_buffer(key.removeprefix('_model.dynamic_actors.'),value)
    dynamic.n_times,dynamic.n_actors=dynamic.actor_positions.shape[:2]
    dynamic.actor_editing=dict(lateral=0.,longitudinal=0.,rotation=0.,index=-1.,height=0.);dynamic.eval()
    lookup={str(file):i for i,file in enumerate(cache['images'])};world_from_train=np.linalg.inv(meta['train_from_world'])
    def transform(record):
        out=np.eye(4);q=record['rotation'];out[:3,:3]=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix();out[:3,3]=record['translation'];return out
    a.output.mkdir(parents=True,exist_ok=True);results=[]
    for path in a.plans:
        plan=json.loads(path.read_text());actor=next(r for r in meta['actors'] if r['instance_token']==plan['instance_token'])
        primary='CAM_'+plan['source_observation']['camera_name'].upper();row=next(r for r in plan['rows'] if r['camera']==primary)
        camera=cache['cameras'][lookup[row['source']]:lookup[row['source']]+1]
        poses,_,ids=dynamic.get_boxes2world(camera.times,flatten=True)
        native=np.eye(4);native[:3]=poses[ids==actor['actor_id']][0].numpy()[:3];box=world_from_train@native
        scan=min(lidar,key=lambda r:abs(r['timestamp']-row['timestamp_us']));file=raw/scan['filename']
        entry=dict(plan=str(path),plan_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),camera=primary,
            camera_timestamp_us=row['timestamp_us'],lidar_timestamp_us=scan['timestamp'],lidar_delta_us=scan['timestamp']-row['timestamp_us'],lidar_file=str(file),
            instance_token=plan['instance_token'],group=path.parent.name)
        if abs(entry['lidar_delta_us'])>100000 or not file.is_file():
            entry.update(status='unavailable_nearby_scan');results.append(entry);continue
        scans=[r for r in lidar if abs(r['timestamp']-row['timestamp_us'])<=a.sweep_window_ms*1000] if a.sweep_window_ms else [scan]
        if not scans:scans=[scan]
        worlds=[];sources=[]
        for observed in sorted(scans,key=lambda r:r['timestamp']):
            source=raw/observed['filename']
            if not source.is_file():continue
            points=np.fromfile(source,dtype=np.float32).reshape(-1,5)[:,:3]
            extrinsic=transform(tables['ego_pose'][observed['ego_pose_token']])@transform(tables['calibrated_sensor'][observed['calibrated_sensor_token']])
            worlds.append(points@extrinsic[:3,:3].T+extrinsic[:3,3])
            sources.append(dict(path=str(source),timestamp_us=observed['timestamp'],sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        world=np.concatenate(worlds)
        entry.update(surface_sweeps=sources,sweep_window_ms=a.sweep_window_ms)
        local=(world-box[:3,3])@box[:3,:3]
        dimensions=dynamic.actor_sizes[actor['actor_id']].numpy();half=dimensions/2
        ring=(np.abs(local[:,:2])<half[:2]+3).all(-1)&(np.abs(local[:,:2])>half[:2]+.25).any(-1)
        near_bottom=np.abs(local[:,2]+half[2])<.75
        selected=local[ring&near_bottom];fit=local_plane(selected)
        entry.update(lidar_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),nearby_surface_points=len(selected),native_dimensions_wlh=dimensions.tolist())
        if fit is None:entry.update(status='insufficient_plane_support');results.append(entry);continue
        coefficients,inliers,residuals=fit
        asset_world=np.asarray(row['world_from_native'])[:3,3];asset_local=(asset_world-box[:3,3])@box[:3,:3]
        surface_at_asset=float(np.r_[asset_local[:2],1]@coefficients)
        entry.update(status='local_plane_diagnostic',plane_z_from_xy=coefficients.tolist(),plane_inliers=int(inliers.sum()),
            inlier_fraction=float(inliers.mean()),median_inlier_residual_m=float(np.median(residuals[inliers])),
            inlier_xy_range_m=np.ptp(selected[inliers,:2],axis=0).tolist(),native_box_bottom_z_local_m=float(-half[2]),
            nominal_asset_bottom_local=asset_local.tolist(),nominal_asset_bottom_above_plane_m=float(asset_local[2]-surface_at_asset),
            native_box_bottom_above_plane_m=float(-half[2]-coefficients[2]),
            limitation='Nearby dominant surface may include sidewalk/curb; nominal asset bottom is the canonical 0.5th percentile of Gaussian centres, not the rendered tire contact.')
        np.savez(a.output/(path.parent.name+'_points.npz'),local_points=selected,inliers=inliers,plane=coefficients)
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        plot=axes[0].scatter(selected[:,0],selected[:,1],c=selected[:,2],s=8,cmap='viridis');fig.colorbar(plot,ax=axes[0],label='local z (m)')
        axes[0].plot([-half[0],half[0],half[0],-half[0],-half[0]],[-half[1],-half[1],half[1],half[1],-half[1]],'k--');axes[0].set(xlabel='box x / width (m)',ylabel='box y / length (m)',aspect='equal')
        axes[1].scatter(selected[:,0],selected[:,2]-selected[:,1]*coefficients[1],s=8,c=np.where(inliers,'tab:blue','lightgray'))
        x=np.array([selected[:,0].min(),selected[:,0].max()]);axes[1].plot(x,coefficients[0]*x+coefficients[2],'k-',label='local surface plane')
        axes[1].axhline(-half[2],color='tab:green',label='native box bottom');axes[1].scatter([asset_local[0]],[asset_local[2]-asset_local[1]*coefficients[1]],c='red',marker='x',s=80,label='nominal asset bottom')
        axes[1].set(xlabel='box x (m)',ylabel='z after fitted y slope removal (m)');axes[1].legend(fontsize=8)
        fig.suptitle(f'{path.parent.name}: nominal bottom - surface = {entry["nominal_asset_bottom_above_plane_m"]:.3f} m');fig.tight_layout();fig.savefig(a.output/(path.parent.name+'.png'),dpi=140);plt.close(fig)
        results.append(entry);print(json.dumps(entry),flush=True)
    (a.output/'report.json').write_text(json.dumps(dict(scene=meta['scene'],checkpoint=meta['checkpoint'],status='diagnostic_only_no_registration_changed',results=results),indent=2)+'\n')


if __name__=='__main__':main()
