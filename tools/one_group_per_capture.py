"""Reuse one already-valid combination per exact physical six-camera capture.

Call only after identity, geometry and per-member signal checks. This does not
invent unions or require more asset generation. Equal-size choices are stable.
"""
import json

POLICY = {'version': 'one_existing_valid_group_per_capture_v1',
          'scope': 'exact scene and all physical camera exposures',
          'selection': 'most members among existing valid groups, stable hash tie break',
          'generate_extra_members': False}


def select(records):
    grouped = {}
    for record in records:
        _, digest, audit, _ = record
        exposures = audit['recipe']['exposures']
        key = (audit['scene'], json.dumps(sorted(exposures), separators=(',', ':')))
        grouped.setdefault(key, []).append(record)
    kept, omitted = [], []
    for key in sorted(grouped):
        choices = sorted(grouped[key], key=lambda r: (-len(r[2]['recipe']['members']), r[1]))
        winner = choices[0]
        kept.append(winner)
        for row in choices[1:]:
            omitted.append(dict(scene=row[2]['scene'], audit=str(row[0]),
                reason='redundant_combination_same_capture',
                retained_audit=str(winner[0]), retained_audit_sha256=winner[1]))
    return kept, omitted
