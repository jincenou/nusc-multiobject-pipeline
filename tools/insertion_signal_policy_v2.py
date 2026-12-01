"""Keep visible nonhuman instances; omit only severe occlusion in every view."""
import math
from tools.insertion_signal_policy import POLICY as BASE_POLICY, assess as assess_pixels

POLICY = dict(BASE_POLICY, version='nonhuman_signal_v2', minimum_visible_fraction=0.15,
    visible_fraction_denominator='same asset alone, clipped to the same camera frame')


def assess(views, member_kinds):
    result = assess_pixels(views, member_kinds)
    result['policy'] = POLICY
    observations = {token: [] for token in member_kinds}
    for view in views:
        for row in view.get('object_visibility', []):
            observations[row['instance_token']].append(row)
    for token, member in result['members'].items():
        if member['human_exempt'] or not member['eligible']:
            continue
        qualifying = []
        for row in observations[token]:
            if row['camera'] not in member['qualifying_cameras']:
                continue
            fraction = row.get('visible_fraction')
            if fraction is None:
                continue
            if not math.isfinite(fraction) or fraction < 0 or fraction > 1:
                raise ValueError('Invalid visible fraction')
            if fraction >= POLICY['minimum_visible_fraction']:
                qualifying.append(row['camera'])
        member.update(eligible=bool(qualifying), qualifying_cameras=sorted(set(qualifying)),
                      reason='visible_signal' if qualifying else 'severe_occlusion_or_missing_fraction')
    eligible = sorted(token for token, member in result['members'].items() if member['eligible'])
    omitted = sorted(set(member_kinds)-set(eligible))
    result.update(eligible_instances=eligible, omitted_instances=omitted,
        disposition='keep' if eligible and not omitted else 'replan_subset' if eligible else 'skip',
        requires_rerender=bool(eligible and omitted))
    return result
