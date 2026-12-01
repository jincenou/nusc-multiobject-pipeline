"""Keep an explicitly requested fresh generation cohort separate from legacy assets."""
import hashlib
import json
import re
from pathlib import Path

from tools.real_instance_identity import identity_aliases, canonical_instance, related_instances


def load_cohort(path=None, frozen=None):
    """A frozen batch carries its own policy; explicit arguments must agree."""
    if frozen:
        if path is not None and Path(path).resolve() != Path(frozen['path']).resolve():
            raise ValueError('Generation cohort differs from frozen batch')
        path = frozen['path']
    if path is None:
        return None
    path = Path(path).resolve()
    payload = path.read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    if frozen and checksum != frozen['sha256']:
        raise ValueError('Frozen generation cohort changed')
    policy = json.loads(payload)
    if (policy.get('schema_version') != 1
            or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', policy.get('cohort_id', ''))
            or policy.get('generation_policy') != 'fresh_once_per_physical_instance'
            or policy.get('legacy_asset_library_lookup') is not False
            or policy.get('reuse_legacy_generations') is not False):
        raise ValueError('Invalid fresh generation cohort policy')
    return dict(path=str(path), sha256=checksum, cohort_id=policy['cohort_id'])


def library_index_for_cohort(cohort):
    if cohort is not None:
        return {}, dict(queried=False, reason='Explicit fresh generation cohort', cohort=cohort)
    from tools.supplement_library_dedup import library_index
    return library_index()


def registry_for_cohort(run, cohort):
    if cohort is None:
        return Path(run) / 'asset_supplement/source_instance_jobs'
    return Path(cohort['path']).parent / 'source_instance_jobs'


def partition_routes(routes, registry, batch, cohort):
    if cohort is None:
        from tools.source_screening_state import partition_generation_registry
        return partition_generation_registry(routes, registry, batch)
    novel, pending, seen = [], [], {}
    aliases = identity_aliases()
    registry = Path(registry)
    for route in routes:
        token = route['source']['instance_token']
        physical = canonical_instance(token, aliases)
        if physical in seen:
            pending.append(dict(obj_id=route['obj_id'], instance_token=token,
                                physical_instance_token=physical,
                                action='reuse_primary_cohort_instance_route',
                                primary_obj_id=seen[physical], cohort=cohort))
            continue
        seen[physical] = route['obj_id']
        receipts = [registry / (t + '.json') for t in set(related_instances(token, aliases)) | {physical}]
        previous = [p for p in receipts if p.exists()]
        if previous:
            # Even the same batch cannot launch a second producer after success,
            # failure or reservation. Recovery must inspect the existing receipt.
            pending.append(dict(obj_id=route['obj_id'], instance_token=token,
                                physical_instance_token=physical,
                                action='existing_cohort_generation_no_new_attempt',
                                registry_receipts=[str(p) for p in sorted(previous)],
                                states=[json.loads(p.read_text())['state'] for p in sorted(previous)],
                                cohort=cohort))
        else:
            novel.append(route)
    return novel, pending
