"""Conservative source admission; mild occlusion stays explicit in receipts."""


def reference_class(reference):
    if not reference.get('real_view_eligible'):
        return None
    quality = reference.get('quality_review', {})
    review = quality.get('review', {})
    if quality.get('accepted') is False:
        return None
    if review.get('occlusion') in ['none', None]:
        return 'clear'
    if (quality.get('accepted') is True and review.get('occlusion') == 'mild'
            and review.get('visible_structure') == 'complete'
            and review.get('mask_alignment') == 'good'
            and review.get('target_is_vehicle') is True):
        return 'reviewed_mild'
    return None


def source_policy(references, allow_reviewed_mild=False, allow_single_clear=False,
                  allow_single_reviewed=False):
    # A copied mask/source is not another independent observation.
    seen = set()
    clear, mild = [], []
    for reference in references:
        identity = reference.get('quality_review', {}).get('source_sha256') or reference.get('source_image')
        if not identity or identity in seen:
            continue
        kind = reference_class(reference)
        if kind:
            seen.add(identity)
            (clear if kind == 'clear' else mild).append(reference)
    if len(clear) >= 2:
        return dict(mode='clear', references=clear, minimum_iou=.75)
    # Reserve a third real exposure for independent validation. Do not relabel
    # partially occluded masks as clear or reduce the overlap requirement.
    if allow_reviewed_mild and mild and len(clear) + len(mild) >= 3:
        return dict(mode='reviewed_mild_holdout', references=clear + mild, minimum_iou=.80)
    if allow_single_clear and len(clear) == 1:
        q = clear[0].get('quality_review', {})
        review = q.get('review', {})
        if (q.get('accepted') is True and review.get('occlusion') == 'none'
                and review.get('visible_structure') == 'complete'
                and review.get('mask_alignment') == 'good'
                and review.get('target_is_vehicle') is True):
            return dict(mode='single_clear_native_geometry', references=clear, minimum_iou=.75)
    if allow_single_reviewed:
        reviewed = [r for r in references if r.get('real_view_eligible')
                    and r.get('quality_review', {}).get('accepted') is True
                    and r.get('source_image') and r.get('rgba_path') and r.get('sha256')]
        if reviewed:
            # Preserve the original review: do not relabel mild/unspecified
            # occlusion as clear. The caller enables this for reviewed pilots.
            return dict(mode='single_reviewed_native_geometry', references=reviewed[:1], minimum_iou=.75)
    return dict(mode='insufficient', references=[], minimum_iou=None)
