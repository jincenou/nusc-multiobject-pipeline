"""Package a visually checked restoration with fresh heading and provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--generation', type=Path, required=True)
    p.add_argument('--front', choices=['A', 'B'], required=True)
    p.add_argument('--route', choices=['B0', 'H'], required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    job = json.loads(a.job.read_text())
    evidence = a.generation / 'renders/evidence.jpg'
    raw = a.generation / 'raw.ply'
    view = job['view']
    if sha(view['source']) != view['source_sha256'] or sha(view['rgba_path']) != view['sha256']:
        raise ValueError('Reviewed real source changed')
    sys.path.insert(0, '/mnt/ojc/pre_flux_pipeline')
    from asset_extraction.export import canonicalize_raw
    a.output.mkdir(parents=True, exist_ok=False)
    heading = dict(front=a.front, confidence=1., source='Visual orbit review; evidence SHA256=' + sha(evidence))
    canonical = canonicalize_raw(raw, a.output/'canonical.ply', route=a.route, category='car', heading=heading)
    canonical['sha256'] = sha(a.output/'canonical.ply')
    source = dict(scene_id=job['scene'], scene_name=job['scene'], scene_token=job['scene_token'],
        instance_token=job['instance_token'], camera_name=view['camera'][4:].lower(),
        source_image=view['source'], source_sha256=view['source_sha256'], sample_data_token=view['sample_data_token'],
        sample_token=view['sample_token'], annotation_token=view['annotation_token'], timestamp_us=view['timestamp_us'],
        bbox_xyxy=view['bbox_xyxy'], camera_intrinsic=view['camera_intrinsic'], camera_to_world=view['camera_to_world'],
        native_size_lwh_m=view['native_size_lwh_m'],
        production_identity=dict(status='matched', native_id='nuscenes:'+job['scene']+':'+job['instance_token'],
            protocol='Recovered prior verified official identity; new asset geometry and heading reviewed'))
    ref = dict(rgba_path=view['rgba_path'], sha256=view['sha256'], source_image=view['source'],
        source_sha256=view['source_sha256'], sample_data_token=view['sample_data_token'],
        timestamp_us=view['timestamp_us'], camera_name=view['camera'][4:].lower(), instance_token=job['instance_token'],
        bbox_xyxy=view['bbox_xyxy'], crop_box=view['crop_box'], real_view_eligible=True,
        quality_review=dict(accepted=True, source_sha256=view['source_sha256'],
            review=dict(target_is_vehicle=True, occlusion='none', visible_structure='complete', mask_alignment='good',
                detail='limited_low_light' if job['scene']=='scene-1004' else 'usable',
                reason='Original exact-instance mask visually checked; new orbit geometry checked separately.')))
    length, width, height = view['native_size_lwh_m']
    asset = dict(uid='reactivation_20261128:'+job['scene']+':'+job['instance_token'], dataset='nuscenes', category='car',
        canonical=canonical, source_path=str(a.output/'canonical.ply'), status='review',
        scale=dict(est_length_m=length, est_width_m=width, est_height_m=height, scale_confidence='measured'),
        provenance=dict(source=source, scene_id=job['scene'], instance_token=job['instance_token'], real_images=[ref],
            source_image=view['source'], source_image_sha256=view['source_sha256'],
            restored_from_asset_id=job['previous_asset_id'], raw_path=str(raw), raw_sha256=sha(raw)),
        quality=dict(geometry_review='usable_for_reinsertion_check', evidence=str(evidence), evidence_sha256=sha(evidence),
            insertion_approved=False, library_published=False))
    (a.output/'asset.json').write_text(json.dumps(asset, indent=2)+'\n')
    (a.output/'source_camera.json').write_text(json.dumps(dict(source, real_images=[ref]), indent=2)+'\n')
    print(json.dumps(dict(asset=asset['uid'], package=str(a.output))))


if __name__=='__main__':
    main()
