"""Choose one source-near capture per newly prepared asset for bounded insertion review."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n')


def source_distance(plan):
    """Prefer an actual source exposure; never invent a pose or new timestamp."""
    anchor = plan.get('source_observation', {}).get('timestamp_us')
    if anchor is None:
        return None
    return min(abs(row['timestamp_us']-anchor) for row in plan['rows'])


def select(spec, new_assets):
    candidates = defaultdict(list)
    for index, bundle in enumerate(spec['bundles']):
        for member in bundle['members']:
            plan = read(member['plan'])
            key = (member['kind'], plan['asset_id'])
            if key in new_assets:
                candidates[key].append((index, source_distance(plan), plan['instance_token']))
    picks = {}; requested = []
    for key, choices in sorted(candidates.items()):
        measured = [x for x in choices if x[1] is not None]
        chosen = min(measured, key=lambda x:(x[1],x[0])) if measured else choices[len(choices)//2]
        picks[chosen[0]] = spec['bundles'][chosen[0]]
        requested.append(dict(kind=key[0],asset_id=key[1],instance_token=chosen[2],
                              source_distance_us=chosen[1],bundle_index=chosen[0]))
    return [(i,picks[i]) for i in sorted(picks)], requested


def build(package_queue, source_roots, output):
    output.mkdir(parents=True, exist_ok=False)
    new_assets = set()
    for root in source_roots:
        for path in (root/'scenes').glob('*/assets/*/admission.json'):
            admission = read(path)
            if admission.get('prepared_groups',0):
                asset = admission['asset'];new_assets.add((asset['kind'],asset['asset_id']))
    jobs = []
    for row in read(package_queue)['scenes']:
        source = Path(row['manifest'])
        if sha(source) != row['manifest_sha256']:
            raise ValueError('Changed package '+str(source))
        spec = read(source); selected, requested = select(spec, new_assets)
        if not selected:
            continue
        folder = output/'scenes'/row['scene'];bundles=[]
        for index,bundle in selected:
            members=[]
            for member in bundle['members']:
                copied=dict(member)
                if member['kind']=='human':
                    # Review and production may run together; never share temporary human exports.
                    key=hashlib.sha256(member['plan'].encode()).hexdigest()[:24]
                    copied.update(motion=str((folder/'temporary_motion'/key).resolve()),temporary_motion=True)
                members.append(copied)
            bundles.append(dict(members=members))
        spec.update(bundles=bundles,combination_policy='all_eligible_once')
        spec.pop('requested_subsets',None)
        manifest=folder/'manifest.json';write(manifest,spec)
        write(folder/'selection.json',dict(source_manifest=str(source),source_manifest_sha256=sha(source),
            requested_new_assets=requested,groups=len(bundles),new_asset_generation=False,
            purpose='One representative original-source-near capture per new asset; shared captures deduplicated. Full eligible object set and six exposures preserved; final visibility evaluated by renderer.'))
        jobs.append(dict(scene=row['scene'],manifest=str(manifest.resolve()),groups=len(bundles),requested_assets=len(requested)))
    loads=[0]*8
    for job in sorted(jobs,key=lambda x:(-x['groups'],x['scene'])):
        gpu=min(range(8),key=lambda g:(loads[g],g));job['gpu']=gpu;loads[gpu]+=job['groups']
    result=dict(package_queue=str(package_queue),jobs=jobs,gpu_group_loads=loads,
        minimum_free_gpu_mib=30000,minimum_free_gib=20,new_asset_generation=False,
        mode='representative_insertion_review_only_not_formal_production')
    write(output/'queue.json',result)
    print(json.dumps(dict(scenes=len(jobs),assets=sum(x['requested_assets'] for x in jobs),groups=sum(x['groups'] for x in jobs),gpu_group_loads=loads)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package-queue',type=Path,required=True)
    p.add_argument('--source-roots',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.package_queue,a.source_roots,a.output)
