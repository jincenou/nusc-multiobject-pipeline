"""Package visually reviewed vehicles for insertion; does not publish assets."""
import argparse, hashlib, json, os, sys
from pathlib import Path

def share_identical_review_payload(canonical, axis):
    """Share immutable bytes only when the existing preview payload is identical."""
    canonical,axis=Path(canonical),Path(axis)
    if not axis.is_file() or canonical.stat().st_size!=axis.stat().st_size:return False
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if digest(canonical)!=digest(axis):return False
    temporary=canonical.with_suffix('.shared.next')
    try:
        os.link(axis,temporary)
        temporary.replace(canonical)
    except OSError:
        temporary.unlink(missing_ok=True)
        return False
    return True

def write_source_camera(out, metadata):
    """Preserve reviewed real references for the downstream source-mask binder."""
    provenance=metadata['provenance']
    source=dict(provenance['source'])
    source['real_images']=provenance.get('real_images', [])
    for key in ('scene_id', 'instance_token'):
        if source.get(key)!=provenance[key]:
            raise ValueError('Package source identity mismatch: '+key)
    path=out/'source_camera.json'
    if path.exists():
        existing=json.loads(path.read_text())
        for key in ('scene_id', 'instance_token'):
            if existing.get(key)!=source[key]:
                raise ValueError('Existing source identity mismatch: '+key)
        # Additional independently reviewed fitting views may have been added.
        return
    path.write_text(json.dumps(source,indent=2)+'\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--batch',type=Path,required=True)
    ap.add_argument('--prepared-root',type=Path,help='Scene registration directory; defaults to the original reconstruction scenes')
    ap.add_argument('--scope-manifest',type=Path,help='Existing scene scope with per-scene prepared paths, including extension scenes')
    ap.add_argument('--reviews',type=Path,help='Explicit immutable geometry review revision; default is batch geometry_reviews.json')
    ap.add_argument('--skip-instance-token',action='append',default=[],help='Explicitly defer a known per-object packaging issue; keep its generated asset')
    a=ap.parse_args()
    b=a.batch.resolve();root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,'/mnt/ojc/pre_flux_pipeline')
    from asset_extraction.export import canonicalize_raw
    read=lambda p:json.loads(Path(p).read_text())
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    generation=read(b/'generation/generation.json');reviews=read(a.reviews or b/'geometry_reviews.json')
    if not set(a.skip_instance_token)<={r['source']['instance_token'] for r in generation['assets']}:
        raise ValueError('Unknown instance in packaging skip list')
    prepared_paths={r['scene']:Path(r['prepared']) for r in read(a.scope_manifest)['records']} if a.scope_manifest else {}
    reviewed={r['item_index']:r for r in reviews}
    for row in generation['assets']:
        if row['source']['instance_token'] in a.skip_instance_token:continue
        review=reviewed.get(row['item_index'],{})
        if review.get('decision')!='proceed_to_insertion' or row['status']!='generated':continue
        evidence=Path(review['evidence'])
        if sha(evidence)!=review['evidence_sha256'] or sha(row['raw_path'])!=row['raw_sha256']:
            raise ValueError('Reviewed geometry changed')
        out=b/'vehicle_packages'/row['obj_id'];out.mkdir(parents=True,exist_ok=True)
        if (out/'asset.json').exists():
            write_source_camera(out,read(out/'asset.json'))
            continue
        prepared_root=a.prepared_root or root/'experiments/full_frame_20261124/scenes'
        prepared=read(prepared_paths.get(row['scene_id'],prepared_root/row['scene_id']/'prepared.json'))
        if prepared['scene'] != row['scene_id']:
            raise ValueError('Scene registration identity mismatch')
        annotations=read(Path(prepared['data'])/'v1.0-trainval/sample_annotation.json')
        ann=next(x for x in annotations if x['token']==row['source']['annotation_token'])
        assert ann['instance_token']==row['source']['instance_token']
        obstacle_mode={'barrier':'long_axis_to_box_long_axis','cone':'upright_cone','trash_can':'long_axis_to_box_long_axis'}.get(row['category'])
        if obstacle_mode and review.get('orientation_mode')!=obstacle_mode:
            raise ValueError('Obstacle requires explicit reviewed geometric orientation')
        heading=None if obstacle_mode else dict(front=review['front'],confidence=review['heading_confidence'],source=review.get('review_method','Visual 16-view review')+'; SHA256='+review['evidence_sha256'])
        canonical=canonicalize_raw(row['raw_path'],out/'canonical.ply',route=row['route'],category=row['category'],heading=heading)
        if obstacle_mode:
            canonical['orientation_review']=dict(mode=obstacle_mode,status='reviewed_for_pilot',
                evidence=str(evidence),evidence_sha256=review['evidence_sha256'])
        canonical['sha256']=sha(out/'canonical.ply')
        axis=b/'asset_review'/f"asset_{row['item_index']:05d}"/'axis.ply'
        if share_identical_review_payload(out/'canonical.ply',axis):
            canonical['immutable_payload_shared_with_review_axis']=str(axis)
        w,l,h=ann['size']
        asset=dict(uid='supplement_20261124:'+row['obj_id'],dataset='nuscenes',category=row['category'],status='review',
            canonical=canonical,source_path=str(out/'canonical.ply'),
            scale=dict(est_length_m=l,est_width_m=w,est_height_m=h,scale_confidence='measured',source='Official source annotation; native dimensions govern insertion'),
            provenance=dict(source=row['source'],scene_id=row['scene_id'],instance_token=ann['instance_token'],
                source_image=row['image_path'],source_image_sha256=row['image_sha256'],real_images=row['real_images'],generation_signature=generation['signature']),
            quality=dict(geometry_review=review,insertion_approved=False,library_published=False))
        (out/'asset.json').write_text(json.dumps(asset,indent=2)+'\n');print(out,flush=True)
        write_source_camera(out,asset)

if __name__=='__main__':main()
