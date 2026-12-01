"""Freeze offline production packages from a dependency audit; never submit GPU jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asset_version_exclusions import excluded_version
from scene_exclusions import excluded_scenes, POLICY as SCENE_REVIEW

OBJECT_TIME_REVIEW = Path(__file__).resolve().parents[1]/'policies/object_time_exclusions.json'
ASSET_VERSION_REVIEW = Path(__file__).resolve().parents[1]/'policies/asset_version_exclusions.json'


def object_time_hold(scene, member, plan, exclusions):
    """Match the physical six-camera capture, independently of render/group hashes."""
    if member.get('kind') == 'human':
        return None
    candidates = [row for row in exclusions if row['scene'] == scene
                  and row['instance_token'] == plan['instance_token']]
    if not candidates:
        return None
    exposures = sorted((row['camera'], row['sample_data_token'], row['timestamp_us'])
                       for row in plan['rows'])
    for row in candidates:
        if exposures == sorted(tuple(value) for value in row['exposures']):
            return row
    return None


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, indent=2)+'\n')


def freeze(audit, review, output, object_time_review=OBJECT_TIME_REVIEW):
    output.mkdir(parents=True, exist_ok=False)
    decisions = read(review)
    global_scene_holds = excluded_scenes()
    scene_evidence = dict(path=str(SCENE_REVIEW), sha256=sha(SCENE_REVIEW)) if SCENE_REVIEW.exists() else None
    time_decisions = read(object_time_review)
    time_exclusions = time_decisions['object_time_exclusions']
    version_exclusions = read(ASSET_VERSION_REVIEW)['asset_exclusions'] if ASSET_VERSION_REVIEW.exists() else []
    version_evidence = dict(path=str(ASSET_VERSION_REVIEW), sha256=sha(ASSET_VERSION_REVIEW)) if version_exclusions else None
    holds = {(x['scene'], x['instance_token']): x['reason'] for x in decisions['instance_exclusions']}
    queue = []; held = []
    for report in sorted((audit/'scenes').glob('*/preparation.json')):
        record = read(report); scene = record['scene']
        if scene in global_scene_holds or scene in record.get('exclusions', []) or scene in decisions.get('scene_exclusions', {}):
            held.append(dict(scene=scene, reason='explicit_scene_exclusion')); continue
        if record['state'] != 'dependencies_present':
            held.append(dict(scene=scene, reason='dependency_repair', report=str(report))); continue
        source = Path(record['source_manifest'])
        if sha(source) != record['source_manifest_sha256']:
            raise ValueError('Source changed: '+str(source))
        spec = read(source); bundles = []; excluded = []; plans = {}; excluded_times = []; excluded_versions = []
        for bundle in spec['bundles']:
            members = []
            for member in bundle['members']:
                p = Path(member['plan']); plan = read(p)
                key = (scene, plan['instance_token'])
                version_hold = excluded_version(scene, plan['asset_id'], plan['instance_token'], plan.get('asset',''), version_exclusions)
                if version_hold:
                    excluded_versions.append(version_hold); continue
                if key in holds:
                    excluded.append(dict(instance_token=key[1], reason=holds[key])); continue
                time_hold = object_time_hold(scene, member, plan, time_exclusions)
                if time_hold:
                    excluded_times.append(time_hold); continue
                members.append(member); plans[str(p)] = sha(p)
            if members:
                bundles.append(dict(members=members))
        if not bundles:
            held.append(dict(scene=scene, reason='no_members_after_inherited_exclusions')); continue
        spec.update(bundles=bundles, combination_policy='all_eligible_once')
        spec.pop('requested_subsets', None)
        folder = output/'scenes'/scene
        write(folder/'manifest.json', spec)
        evidence = dict(scene=scene, created=time.time(), source_version=record['source_version'],
            source_manifest=str(source), source_manifest_sha256=sha(source),
            dependency_audit=str(report), dependency_audit_sha256=sha(report),
            manifest_sha256=sha(folder/'manifest.json'), plans=plans,
            review=str(review), review_sha256=sha(review),
            object_time_review=str(object_time_review), object_time_review_sha256=sha(object_time_review),
            excluded_object_times=excluded_times,
            asset_version_review=version_evidence,
            scene_exclusion_review=scene_evidence,
            excluded_asset_versions=list({r['asset_id']:r for r in excluded_versions}.values()),
            excluded_instances=list({x['instance_token']:x for x in excluded}.values()),
            group_exclusions= [x for x in decisions['group_exclusions'] if x['scene']==scene],
            final_visibility='Render jointly, apply existing object-time visibility policy; humans exempt.',
            review_scope='Reuse hash-bound existing review evidence; no new visual certification.',
            state='prepared_offline_not_submitted', temporary_human_exports='Materialize at rendering, not new asset generation')
        write(folder/'evidence.json', evidence)
        queue.append(dict(scene=scene, manifest=str((folder/'manifest.json').resolve()),
            manifest_sha256=evidence['manifest_sha256'], groups=len(bundles), source_version=record['source_version']))
    write(output/'queue.json', dict(created=time.time(), scenes=queue, held=held,
        policy='Not submitted. Reconcile against already produced captures before scheduling; do not blindly rerender.',
        object_time_review=str(object_time_review), object_time_review_sha256=sha(object_time_review),
        asset_version_review=version_evidence,
        scene_exclusion_review=scene_evidence,
        minimum_free_gib=20, combination_policy='all_eligible_once', new_asset_generation=False))
    print(json.dumps(dict(scenes=len(queue), groups=sum(x['groups'] for x in queue), held=len(held))))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--object-time-review',type=Path,default=OBJECT_TIME_REVIEW)
    a=p.parse_args();freeze(a.audit,a.review,a.output,a.object_time_review)
