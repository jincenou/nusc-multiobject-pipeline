"""Source-image rejection rules, deliberately separate from render alpha gates."""
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = ROOT / 'policies/raw_source_candidate_policy.json'
FEEDBACK_PATH = ROOT / 'policies/raw_source_demo_feedback.json'


@lru_cache(maxsize=1)
def policy():
    return json.loads(POLICY_PATH.read_text())


def size_rejection(category, bbox_xyxy):
    if category.startswith('human.'):
        return None
    x0, y0, x1, y1 = bbox_xyxy
    width, height = x1-x0, y1-y0
    rules = policy()['nonhuman']
    if width * height < rules['minimum_projected_box_area_pixels']:
        return 'raw_projected_box_area_below_initial_floor'
    if min(width, height) < rules['minimum_projected_box_short_side_pixels']:
        return 'raw_projected_box_short_side_below_initial_floor'
    return None


@lru_cache(maxsize=1)
def feedback():
    return json.loads(FEEDBACK_PATH.read_text()) if FEEDBACK_PATH.exists() else {'decisions': []}


def reviewed_rejection(scene, instance, sample_token, source_token=None):
    for row in feedback()['decisions']:
        if row['scene'] != scene or row['instance_token'] != instance or row['decision'] != 'exclude':
            continue
        if row['sample_token'] == sample_token or source_token in row.get('source_sample_data_tokens', []):
            return row['reason']
    # Older capture-specific decisions still apply to their exact exposures.
    # They are not promoted to scene-wide or permanent instance exclusions.
    for row in object_time_exclusions():
        if row['scene'] == scene and row['instance_token'] == instance:
            if source_token in {exposure[1] for exposure in row['exposures']}:
                return row['reason']
    return None


@lru_cache(maxsize=1)
def object_time_exclusions():
    path = ROOT / 'policies/object_time_exclusions.json'
    return json.loads(path.read_text())['object_time_exclusions']
