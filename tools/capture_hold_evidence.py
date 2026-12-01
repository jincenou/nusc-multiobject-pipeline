"""Explain terminal capture holds from preserved renderer evidence on CPU."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path)
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def capture_id(scene, exposures):
    return scene+':'+next(row['sample_data_token'] for row in exposures if row['camera']=='CAM_FRONT')


def explain(fresh, capture):
    fresh = Path(fresh)
    queue = capture['queue']
    folder = Path(queue['output'])
    status_path = folder/'pipeline_status.json'
    status = read(status_path)
    assert status['state'] == 'deferred' and not (folder/'save_receipt.json').exists()
    spec_path = Path(queue['spec']['path'])
    assert ref(spec_path)['sha256'] == queue['spec']['sha256']
    spec = read(spec_path)
    frame = next(row for row in spec['temporal_contract']['captures']
                 if capture_id(row['scene'],row['exposures']) == capture['capture_id'])
    result = dict(capture_id=capture['capture_id'],scene=frame['scene'],
        complete_members=frame['members'],output=str(folder),
        category='other_execution_failure',reason=status['reason'],
        evidence=[ref(status_path),ref(spec_path)],global_asset_rejection=False)
    for filename,category in [('capture_resource_holds01.json','cuda_out_of_memory'),
                               ('capture_execution_holds01.json','historical_visibility_subset_rejected')]:
        path = fresh/filename
        if not path.exists():
            continue
        old = next((row for row in read(path)['captures'] if row['capture_id']==capture['capture_id']),None)
        if old is not None:
            result.update(category=category,reason=old.get('reason',read(path).get('scope')))
            result['evidence'].append(ref(path))
            if 'original_signal' in old:
                signal_path = Path(old['original_signal']['path'])
                assert ref(signal_path)['sha256']==old['original_signal']['sha256']
                result['evidence'].append(ref(signal_path))
            return result
    batch = status.get('shared_render_batch')
    if batch:
        for path in (Path(batch)/'pilot/capture_holds').glob('*.json'):
            hold = read(path)
            if capture_id(hold['scene'],hold['exposures']) != capture['capture_id']:
                continue
            assert hold['state']=='held_complete_capture_no_retry'
            assert set(hold['instance_tokens'])==set(frame['members'])
            signal = hold['signal']
            assert signal['frozen_membership_preserved'] and not signal['automatic_subset_retry']
            assert not signal['requires_rerender']
            result.update(category='rendered_visibility_insufficient',reason=signal['hold_reason'],
                affected_members={token:row['reason'] for token,row in signal['members'].items() if not row['eligible']},
                automatic_subset_retry=False,frozen_membership_preserved=True)
            result['evidence'].append(ref(path))
            result['evidence'].append(ref(Path(batch)/'pilot_receipt.json'))
            return result
    # Keep unknown errors explicit for the root's final requirement audit.
    return result
