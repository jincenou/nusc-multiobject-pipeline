"""Apply prospective obstacle feedback while preserving selected real instances."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from tools.real_instance_identity import canonical_instance

POLICY = Path(__file__).resolve().parents[1] / 'policies/raw_source_candidate_policy.json'


@lru_cache(maxsize=4)
def _read(path, mtime_ns):
    return json.loads(Path(path).read_text())


def _load(path):
    path = Path(path)
    return _read(str(path), path.stat().st_mtime_ns)


def _reviewed_slatted_barricade(instance_token, subtype, evidence):
    """Admit this non-water-barrier form only with exact, hashed GT evidence."""
    if subtype != 'portable_slatted_construction_barricade' or not evidence:
        return False
    path = Path(evidence['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != evidence['sha256']:
        raise ValueError('Barrier subtype review changed')
    review = _load(path)
    if not review.get('source_review_complete'):
        return False
    if review.get('explicit_non_water_barrier_subtypes', {}).get(instance_token) != subtype:
        return False
    index_ref = review['source_index']
    index_path = Path(index_ref['path'])
    if hashlib.sha256(index_path.read_bytes()).hexdigest() != index_ref['sha256']:
        raise ValueError('Barrier subtype source index changed')
    index = _load(index_path)
    name = index['names'].get(instance_token)
    accepted = review.get('accept', {}).get(name, [])
    if not accepted or not review.get('viewed_panels'):
        return False
    panels = {p['path']: p['sha256'] for p in index['panels']}
    for panel in review['viewed_panels']:
        if (panels.get(panel['path']) != panel['sha256'] or
                hashlib.sha256(Path(panel['path']).read_bytes()).hexdigest() != panel['sha256']):
            raise ValueError('Barrier subtype viewed panel changed')
    for frame_index in accepted:
        members = index['frames'][frame_index]['members']
        if not any(m['instance_token'] == instance_token and
                   m['category'] == 'movable_object.barrier' for m in members):
            return False
    return True


def obstacle_source_block(instance_token, category, subtype=None, subtype_review=None):
    """Unknown new barriers need a GT subtype review; old selections remain valid.

    A category label alone cannot distinguish a plastic water barrier from
    concrete. The optional subtype must come from the direct source review.
    This check does not replace masks, geometry, temporal or identity checks.
    """
    if category not in {'barrier', 'movable_object.barrier'}:
        return None
    policy = _load(POLICY).get('obstacle_selection_update')
    if not policy:
        return None
    exemption = policy['existing_selected_exemption']
    path = Path(exemption['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != exemption['sha256']:
        raise ValueError('Existing selected obstacle exemption changed')
    existing = {r['physical_instance_token'] for r in _load(path)['records']}
    if canonical_instance(instance_token) in existing:
        return None
    if subtype in policy['allowed_other_barrier_subtypes']:
        return None
    if _reviewed_slatted_barricade(instance_token, subtype, subtype_review):
        return None
    excluded = subtype in policy['excluded_new_subtypes']
    return dict(instance_token=instance_token, category=category,
                subtype=subtype, policy=str(POLICY),
                status='excluded_new_plastic_water_barrier' if excluded else 'pending_explicit_barrier_subtype_review',
                reason='New plastic water-filled barriers are excluded; existing selected instances continue.'
                if excluded else 'Review the actual GT subtype before admitting a new barrier; category alone is insufficient.')
