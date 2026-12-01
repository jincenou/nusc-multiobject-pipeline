"""Keep the active rigid intake separate from the preserved human workflow."""
import json
from functools import lru_cache
from pathlib import Path

POLICY_PATH = Path(__file__).resolve().parents[1] / 'policies/source_track_policy.json'
TEMPORAL_POLICY_PATH = POLICY_PATH.with_name('rigid_temporal_policy_v3.json')


@lru_cache(maxsize=1)
def policy():
    # The original file is bound into completed source-review receipts. Keep
    # that evidence immutable and overlay the current temporal requirements.
    result = json.loads(POLICY_PATH.read_text())
    temporal = json.loads(TEMPORAL_POLICY_PATH.read_text())
    for key in ('minimum_rigid_objects_at_reference', 'maximum_retained_times_per_real_instance',
                'minimum_times_per_clip', 'maximum_times_per_clip', 'instance_can_span_multiple_clips'):
        result[key] = temporal[key]
    result['temporal_policy_path'] = str(TEMPORAL_POLICY_PATH)
    return result


def category_enabled(category, track=None):
    track = track or policy()['active_source_track']
    if track not in {'rigid', 'human', 'all'}:
        raise ValueError('Unknown source track: ' + str(track))
    human = category == 'human' or category.startswith('human.')
    return track == 'all' or (human if track == 'human' else not human)
