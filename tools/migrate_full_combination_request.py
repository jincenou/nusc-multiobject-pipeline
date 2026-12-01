"""Migrate an unstarted queue request without modifying its immutable source."""
import hashlib,json
from pathlib import Path


def migrate(request_path, destination):
    request_path,destination=Path(request_path),Path(destination)
    request=json.loads(request_path.read_text());source=Path(request['manifest'])
    if hashlib.sha256(source.read_bytes()).hexdigest()!=request['manifest_sha256']:
        raise ValueError('Queued manifest changed')
    if request.get('renderer') in {'render_object_subsets_v8.py','render_object_subsets_v9.py'}:
        if json.loads(source.read_text()).get('combination_policy') != 'all_eligible_once':
            raise ValueError('Full-combination renderer requires all_eligible_once')
        return source
    if (destination/'delta_launch.json').exists() or (destination/'delta_exit.json').exists():
        raise ValueError('Only unstarted delta requests may migrate')
    manifest=json.loads(source.read_text());manifest['combination_policy']='all_eligible_once'
    for i,bundle in enumerate(manifest['bundles']):
        if bundle.get('requested_subsets') != []:
            bundle.pop('requested_subsets',None)
        for member in bundle['members']:
            if member['kind']=='human':
                token=json.loads(Path(member['plan']).read_text())['instance_token']
                member['motion']=str((destination/'motion'/str(i)/token).resolve())
                member['temporary_motion']=True
    destination.mkdir(parents=True,exist_ok=True)
    target=destination/'all_eligible_manifest.json'
    payload=json.dumps(manifest,indent=2)+'\n'
    if target.exists() and target.read_text()!=payload:raise ValueError('Migration manifest changed')
    target.write_text(payload)
    backup=destination/'request_before_combination_migration.json'
    if not backup.exists():backup.write_text(json.dumps(request,indent=2)+'\n')
    request.update(manifest=str(target.resolve()),manifest_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),renderer='render_object_subsets_v8.py',combination_policy='all_eligible_once')
    tmp=request_path.with_suffix('.migration.tmp');tmp.write_text(json.dumps(request,indent=2)+'\n');tmp.replace(request_path)
    return target
