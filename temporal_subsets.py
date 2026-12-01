"""Plan combinations over contiguous physical captures.

All-eligible clips preserve their identity across natural membership changes.
The caller determines eligible members; legacy subset sampling is unchanged.
"""
import hashlib
import json

from object_subsets import sample_subsets


def temporal_variant_id(segment_id, subset, combination_policy):
    identity = ('all_eligible_once' if combination_policy == 'all_eligible_once' else subset)
    return hashlib.sha256(json.dumps([segment_id, identity], separators=(',', ':')).encode()).hexdigest()


def plan_temporal_subsets(captures, *, scene, seed, additional_budget, max_gap_us,
                          combination_policy='legacy_subsets'):
    if combination_policy not in ('legacy_subsets', 'all_eligible_once'):
        raise ValueError('Unknown combination policy')
    if type(max_gap_us) is not int or max_gap_us <= 0:
        raise ValueError('Positive maximum physical capture gap required')
    ordered = sorted(captures, key=lambda row: (row['timestamp_us'], row['capture_id']))
    ids = [row['capture_id'] for row in ordered]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate physical capture ID')
    result = []
    previous = None
    for row in ordered:
        tokens = tuple(sorted(row['supported_instances']))
        if not tokens or len(tokens) != len(set(tokens)):
            raise ValueError('Require distinct supported instances')
        if type(row['timestamp_us']) is not int:
            raise ValueError('Integer exposure timestamp required')
        boundary = (previous is None or
                    (combination_policy == 'legacy_subsets' and tokens != previous['tokens']) or
                    row['timestamp_us'] - previous['timestamp_us'] > max_gap_us)
        if boundary:
            context = json.dumps([scene, row['capture_id'], tokens], separators=(',', ':'))
            segment_id = hashlib.sha256(context.encode()).hexdigest()
            subsets = ([tokens] if combination_policy == 'all_eligible_once' else
                       sample_subsets(tokens, seed=seed, context=context,
                                      additional_budget=additional_budget))
            frame_index = 0
        else:
            frame_index += 1
        if combination_policy == 'all_eligible_once':
            subsets = [tokens]
        result.append(dict(capture_id=row['capture_id'], timestamp_us=row['timestamp_us'],
            segment_id=segment_id, frame_index=frame_index, subsets=subsets,
            combinations=[dict(instance_tokens=list(subset), temporal_variant_id=temporal_variant_id(
                segment_id, subset, combination_policy))
                for subset in subsets]))
        previous = dict(tokens=tokens, timestamp_us=row['timestamp_us'])
    return result
