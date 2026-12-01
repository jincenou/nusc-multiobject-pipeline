"""Scoped generation-suitability checks for oversized freight vehicles.

Dimensions trigger review, never stand in for a user-specified length limit.
Explicit decisions are keyed by official instance identity, not asset filename.
"""
import json
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[1]/'policies/raw_source_large_vehicle_policy.json'


def assess_vehicle_scale(scope, instance_token, category=None, size_wlh_m=None):
    if not POLICY_PATH.exists():
        return None
    policy = json.loads(POLICY_PATH.read_text())
    root = Path(policy['scope_root']).resolve()
    path = Path(scope).resolve()
    if path != root and root not in path.parents:
        return None
    explicit = next((row for row in policy['instance_decisions']
                     if row['instance_token'] == instance_token), None)
    if explicit:
        return dict(explicit, policy=str(POLICY_PATH))
    if category not in policy['review_trigger']['categories'] or size_wlh_m is None:
        return None
    if len(size_wlh_m) != 3 or min(size_wlh_m) <= 0:
        raise ValueError('Expected positive nuScenes width/length/height in metres')
    width, length, height = size_wlh_m
    trigger = policy['review_trigger']
    if (length >= trigger['length_m'] or width >= trigger['width_m']
            or height >= trigger['height_m'] or length/width >= trigger['length_width_ratio']):
        return dict(instance_token=instance_token, decision='pending_large_vehicle_review',
                    reason='Dimensions flag a potentially oversized freight vehicle; inspect whole shape and generation suitability before admission.',
                    size_wlh_m=list(size_wlh_m), policy=str(POLICY_PATH))
    return None


def vehicle_scale_block(scope, instance_token, category=None, size_wlh_m=None):
    result = assess_vehicle_scale(scope, instance_token, category, size_wlh_m)
    return result if result and result['decision'] != 'allow_after_scale_review' else None
