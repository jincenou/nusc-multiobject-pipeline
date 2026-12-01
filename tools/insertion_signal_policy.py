"""Moderate per-instance visibility screen, calibrated against user-reviewed examples.

Evaluate real joint-render visibility, never sum different cameras to pass.
Human size/distance exemption does not imply geometry or identity approval.
"""
import math

POLICY = dict(version='nonhuman_signal_v1', minimum_visible_pixels=1000,
              minimum_alpha_mass=500.0, human_exempt=True,
              pixel_alpha_threshold=0.01)


def assess(views, member_kinds):
    observations = {token: [] for token in member_kinds}
    for view in views:
        for row in view.get('object_visibility', []):
            token = row['instance_token']
            if token not in observations:
                raise ValueError('Visibility references an absent member')
            observations[token].append(row)
    members = {}
    for token, kind in member_kinds.items():
        if kind not in ('human', 'rigid'):
            raise ValueError('Unknown member kind: ' + str(kind))
        qualifying = []
        for row in observations[token]:
            pixels, mass = row['visible_pixels'], row['alpha_mass']
            if not math.isfinite(mass) or mass < 0 or pixels < 0:
                raise ValueError('Invalid visibility measurement')
            if abs(row['alpha_threshold'] - POLICY['pixel_alpha_threshold']) > 1e-8:
                raise ValueError('Incompatible visible-pixel threshold')
            if pixels >= POLICY['minimum_visible_pixels'] and mass >= POLICY['minimum_alpha_mass']:
                qualifying.append(row['camera'])
        members[token] = dict(eligible=kind == 'human' or bool(qualifying),
                              human_exempt=kind == 'human',
                              qualifying_cameras=sorted(set(qualifying)),
                              reason=('human_exempt' if kind == 'human' else
                                      'visible_signal' if qualifying else
                                      'insufficient_signal' if observations[token] else 'missing_visibility'))
    eligible = sorted(t for t, row in members.items() if row['eligible'])
    omitted = sorted(set(members) - set(eligible))
    return dict(policy=POLICY, members=members, eligible_instances=eligible,
                omitted_instances=omitted,
                disposition='keep' if eligible and not omitted else 'replan_subset' if eligible else 'skip',
                requires_rerender=bool(eligible and omitted))
