"""Preserve GT source membership while freezing all usable execution members."""
import copy
from pathlib import Path

from tools.source_screening_state import read,sha,capture_identity

EXCLUSION_REASONS={
    'native_actor_unavailable_at_capture','source_mask_unusable','geometry_unusable',
    'binding_failed','generation_failed','category_policy_excluded','explicit_issue_hold',
    'target_view_quality_unusable',
    'source_input_quality_unusable',
}


def validate_current_asset_holds(spec):
    """A later random-sample hold also applies to an already frozen queue."""
    from tools.freeze_reviewed_supplement import batch_deferrals
    for asset in spec.get('assets',[]):
        if asset['instance_token'] in batch_deferrals(Path(asset['package'])):
            raise ValueError('Asset has a current explicit issue hold: '+asset['instance_token'])


def evidence_matches(link):
    if not isinstance(link,dict) or not link.get('path') or not link.get('sha256'):
        raise ValueError('Execution decisions require immutable evidence')
    if sha(link['path'])!=link['sha256']:
        raise ValueError('Execution membership evidence changed')


def effective_frames(review):
    """Return virtual execution frames; never rewrite stored source decisions."""
    frames=copy.deepcopy(review['frames'])
    link=review.get('execution_membership')
    if link is None:return frames
    evidence_matches(link);execution=read(link['path'])
    if execution.get('schema_version')!=1 or execution.get('policy')!='all_terminal_usable_members_once':
        raise ValueError('Unknown execution membership policy')
    source_link=execution['source_review'];evidence_matches(source_link)
    if source_link!=review.get('derived_from_source_review'):
        raise ValueError('Execution decisions refer to a different original GT review')
    original=read(source_link['path'])
    if original['scene']!=review['scene'] or not original['source_membership_review_complete']:
        raise ValueError('Original source review is incomplete or belongs to another scene')
    raw={capture_identity(dict(scene=review['scene'],**f)):f for f in original['frames']}
    decisions={r['capture_id']:r for r in execution['captures']}
    expected={capture_identity(dict(scene=review['scene'],**f)) for f in frames}
    if len(decisions)!=len(execution['captures']) or set(decisions)!=expected:
        raise ValueError('Execution decisions must cover exactly the selected captures')
    for frame in frames:
        key=capture_identity(dict(scene=review['scene'],**frame));source=raw[key];decision=decisions[key]
        for field in ['exposures','timestamp_us','source_qualified_instances']:
            if frame[field]!=source[field]:
                raise ValueError('Original GT frame/source membership must remain unchanged')
        tokens=set(source['source_qualified_instances']);outcomes=decision['outcomes']
        if set(outcomes)!=tokens or set(decision['source_qualified_instances'])!=tokens:
            raise ValueError('Every source-qualified instance needs one execution outcome')
        usable=[]
        for token,outcome in outcomes.items():
            if not outcome.get('evidence'):
                raise ValueError('Missing execution evidence for '+token)
            for proof in outcome['evidence']:evidence_matches(proof)
            if outcome['state']=='usable':usable.append(token)
            elif outcome['state']=='excluded':
                if outcome.get('reason') not in EXCLUSION_REASONS:
                    raise ValueError('Exclusion must record an explicit execution limitation')
            else:
                raise ValueError('Pending work cannot be silently excluded from a frozen capture')
        final=decision['final_members']
        if len(final)!=len(set(final)) or set(final)!=set(usable):
            raise ValueError('Final combination must contain every usable member exactly once')
        if not final:raise ValueError('No usable execution members')
        frame['original_source_qualified_instances']=frame['source_qualified_instances']
        frame['source_qualified_instances']=list(final)
    return frames


def validate_contract_membership(review,contract):
    frames=effective_frames(review)
    expected={capture_identity(dict(scene=review['scene'],**f)):f for f in frames}
    if len(contract['captures'])!=len(expected):raise ValueError('Contract capture count changed')
    seen=set()
    for capture in contract['captures']:
        key=capture_identity(capture)
        if key not in expected or key in seen:raise ValueError('Contract capture identity changed')
        source=expected[key];seen.add(key)
        if (capture['exposures']!=source['exposures'] or capture['timestamp_us']!=source['timestamp_us']
                or set(capture['members'])!=set(source['source_qualified_instances'])
                or set(capture['eligible_instances'])!=set(capture['members'])):
            raise ValueError('Contract differs from frozen complete execution membership')
    return frames
