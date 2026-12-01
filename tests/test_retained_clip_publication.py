import copy

import pytest

from tools import source_screening_state as state
from tools.publish_production_dataset import FileVerifier, validate_retained_clip_contract


def allocated(tmp_path, count=3):
    frames = []
    for i in range(count):
        tokens = ['a'*32, 'b'*32, 'c'*32]
        frames.append(dict(scene='scene-test', timestamp_us=1_000_000+i*100_000,
            exposures=[dict(camera=c, sample_data_token=f'{c}-{i}', timestamp_us=1_000_000+i*100_000+j*1000)
                       for j, c in enumerate(sorted(state.CAMERAS))],
            members=tokens, eligible_instances=tokens))
    clip = dict(clip_id='clip-one', captures=frames,
        center_capture_id=state.capture_identity(frames[count//2]),
        sampling_validation=dict(status='validated', evidence='reviewed sequence', maximum_gap_us=150000))
    ledger = tmp_path/'ledger.json'
    state.commit_clips(ledger, [clip])
    config = dict(retained_times_ledger=dict(path=str(ledger), sha256=state.sha(ledger)))
    accepted = [(None, None, dict(scene=f['scene'], views=copy.deepcopy(f['exposures']),
                                 instance_tokens=list(f['members'])), None) for f in frames]
    return config, accepted, ledger


def test_exact_complete_clip_is_bound_to_global_counts(tmp_path):
    config, accepted, _ = allocated(tmp_path)
    result = validate_retained_clip_contract(accepted, config, FileVerifier())
    assert result['published_clip_ids'] == ['clip-one']
    assert result['published_captures'] == 3
    assert result['physical_instance_counts'] == {c*32: 3 for c in 'abc'}


@pytest.mark.parametrize('fault', ['missing_time', 'wrong_members', 'changed_exposure', 'duplicate', 'unallocated'])
def test_no_silent_time_member_or_exposure_changes(tmp_path, fault):
    config, accepted, _ = allocated(tmp_path)
    if fault == 'missing_time':
        accepted.pop()
    elif fault == 'wrong_members':
        accepted[0][2]['instance_tokens'].pop()
    elif fault == 'changed_exposure':
        accepted[0][2]['views'][0]['timestamp_us'] += 100
    elif fault == 'duplicate':
        accepted.append(accepted[0])
    else:
        next(v for v in accepted[0][2]['views'] if v['camera'] == 'CAM_FRONT')['sample_data_token'] = 'different'
    with pytest.raises(ValueError):
        validate_retained_clip_contract(accepted, config, FileVerifier())


def test_changed_count_receipt_is_not_trusted_even_with_new_file_hash(tmp_path):
    config, accepted, ledger = allocated(tmp_path)
    data = state.read(ledger)
    data['counts']['a'*32] = 1
    state.write(ledger, data)
    config['retained_times_ledger']['sha256'] = state.sha(ledger)
    with pytest.raises(ValueError, match='identity/count'):
        validate_retained_clip_contract(accepted, config, FileVerifier())


def test_legacy_publisher_without_new_ledger_is_unchanged():
    assert validate_retained_clip_contract([], {}, FileVerifier()) is None
