"""Publish explicitly reviewed assets using the existing compact-bank contract.

Asset admission does not approve training pairs. Preserve exact insertion scope
and fitted metric scale rather than recomputing it from the original annotation.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--reviews',type=Path,required=True)
    p.add_argument('--library',type=Path,default=Path('/mnt/ojc/workplace1/asset_library'))
    p.add_argument('--publish',action='store_true')
    p.add_argument('--output',type=Path,help='Versioned publication receipt; existing receipts are not overwritten')
    a=p.parse_args();b=a.batch.resolve()
    if a.output and a.output.exists():
        raise FileExistsError(a.output)
    sys.path.insert(0,'/mnt/ojc/DriveLab')
    from asset_extraction.rigid_publication import entry_from_metadata, validate_ply, atomic_json
    from asset_extraction.compact_bank import publish
    from supplement_library_dedup import library_index
    legacy_path=b.parent/'all_222/legacy_tracks_v1/records.json'
    legacy=json.loads(legacy_path.read_text())
    central=json.loads((a.library/'manifests/asset_library_rigid.json').read_text())['assets']
    live_index,_=library_index(a.library)
    results=[]
    for review in json.loads(a.reviews.read_text()):
        if review['decision']!='accept_asset_pair_pending':continue
        for key in ('plan','audit'):
            if sha(review[key])!=review[key+'_sha256']:raise ValueError('Reviewed insertion changed')
        for panel in review['panels']:
            if sha(panel['path'])!=panel['sha256']:raise ValueError('Review panel changed')
        package=Path(review['asset_directory']) if review.get('asset_directory') else b/'vehicle_packages'/review['asset']
        asset=json.loads((package/'asset.json').read_text())
        plan=json.loads(Path(review['plan']).read_text());audit=json.loads(Path(review['audit']).read_text())
        if audit.get('diagnostic_static_box_clearance') is not None or audit.get('status','').startswith('diagnostic'):
            raise ValueError('Diagnostic box cuts cannot approve library admission')
        instance=review['instance_token'];scene=review['scene']
        if not instance==asset['provenance']['instance_token']==plan['instance_token']==audit['instance_token']:
            raise ValueError('Publication identity mismatch')
        if len(audit['views'])!=6 or any(v.get('restoration_max_error')!=0 for v in audit['views']):
            raise ValueError('Incomplete six-camera restoration check')
        for view in audit['views']:
            for record in view['files'].values():
                if sha(Path(review['audit']).parent/record['path'])!=record['sha256']:
                    raise ValueError('Reviewed rendered file changed')
        local_uid='supplement_20261124_'+instance
        global_uid=f'nuscenes:{scene}:{local_uid}'
        conflicts=[r for r in live_index.get(instance,[]) if r['asset_id']!=global_uid]
        legacy_hits=[r['asset_id'] for r in legacy if any(instance in json.dumps(c) for c in r['candidates'])]
        if conflicts:
            results.append(dict(instance_token=instance,action='reuse_existing' if any(r['action']=='reuse_existing' for r in conflicts) else 'hold_existing_for_review',
                                existing_assets=conflicts,published=False,pair_quality_approved=False))
            continue
        if legacy_hits:raise ValueError(f'Possible existing legacy instance asset: {legacy_hits}')
        canonical=asset['canonical']
        if sha(canonical['canonical_path'])!=canonical['sha256']:raise ValueError('Canonical payload changed')
        scale=plan['uniform_scale']*math.exp(plan['registration']['parameters'][4])
        dimensions=[float(v)*scale for v in canonical['size_xyz']]
        asset_class=asset['category'] if asset['category'] in {'cone','barrier'} else 'vehicle'
        row=copy.deepcopy(asset);row.update(uid=local_uid,status='keep',**{'class':asset_class})
        row['scale']=dict(est_length_m=dimensions[0],est_width_m=dimensions[1],est_height_m=dimensions[2],
            scale_confidence='medium',source='Preserve reviewed shared uniform insertion fit; not original annotation dimensions',
            metric_scale=scale,plan_sha256=review['plan_sha256'])
        row['quality'].update(insertion_geometry_approved=True,pair_quality_approved=False,
            admission_review=review,known_appearance_gap='Contact shadow missing or incomplete; photometric mismatch remains',
            library_published=True)
        row['provenance']['deduplication']=dict(legacy_records_checked=len(legacy),legacy_records_sha256=sha(legacy_path),
            matching_proposals=legacy_hits,unresolved_legacy_records_preserved=True,
            limitation='No matching existing binding or legacy proposal found; unresolved source records are not proof of absence')
        row['provenance']['insertion_binding']=dict(instance_token=instance,scene_id=scene,
            plan=review['plan'],plan_sha256=review['plan_sha256'],checkpoint=audit['checkpoint'],
            metric_scale=scale,dimensions_lwh_m=dimensions,box_correction=plan['registration']['box_correction'],
            initial_box_from_asset=plan.get('initial_box_from_asset'),
            reviewed_sample_data_tokens=[v['sample_data_token'] for v in audit['views']],
            scope='Same real instance only; other times/views require insertion checks, no pair approval implied')
        entry,scale_evidence=entry_from_metadata(dict(row,global_uid=global_uid))
        validate_ply(canonical['canonical_path'],entry['size_xyz'])
        if abs(scale_evidence['scale']-scale)>1e-8:raise ValueError('Publication altered fitted metric scale')
        if a.publish:
            published=publish({'assets':{local_uid:{'status':'keep','entry':row}}},a.library,dataset='nuscenes',scene_id=scene)
            if len(published)!=1 or published[0]['publication_status']!='published':raise ValueError('Asset was not published')
            target=a.library/published[0]['source_path']
            if sha(target)!=canonical['sha256']:raise ValueError('Published payload differs')
        results.append(dict(global_uid=global_uid,instance_token=instance,metric_scale=scale,
                            asset_path=entry['asset_path'],published=a.publish,pair_quality_approved=False))
    output=dict(assets=results,count=len(results),publication_executed=a.publish,
                published_new=sum(r['published'] for r in results),reuse_existing=sum(r.get('action')=='reuse_existing' for r in results),pair_quality_approved=False)
    atomic_json(a.output or b/('publication_ground_v2.json' if a.publish else 'publication_ground_v2_preflight.json'),output)
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
