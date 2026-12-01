"""Freeze completed, integrity-audited scenes for the existing publisher.

This prepares evidence only. A final-output visual review is still required.
It never publishes or changes the dataset current pointer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def prepare(config_path, scenes, output):
    config = read(config_path)
    root = Path(config['run_root'])
    tasks, reports = [], []
    if output.exists():
        raise ValueError('Use a new immutable snapshot directory')
    for scene in sorted(set(scenes)):
        if scene == 'scene-0012' or scene in config.get('excluded_scenes', []):
            raise ValueError('Excluded scene: ' + scene)
        render = root/'continuation'/scene/'full'
        status = read(render/'status.json')
        if status['state'] != 'finished_candidates' or status['counters']['failed']:
            raise ValueError('Scene rendering not successfully finished: ' + scene)
        manifest = root/'scenes'/scene/'manifest.json'
        approval_path = render.parent/'approval.json'
        approval = read(approval_path) if approval_path.exists() else {}
        reviewed = approval.get('approved') is True and approval.get('manifest_sha256') == sha(manifest)
        admission_path = render.parent/'admission.json'
        admission = read(admission_path) if admission_path.exists() else {}
        pilot_recipe = render.parent/'pilot/recipe.json'
        basic_ready = (config.get('admission_mode') == 'prepared_and_pilot_pass'
            and admission.get('mode') == 'prepared_and_pilot_pass'
            and admission.get('manifest_sha256') == sha(manifest)
            and pilot_recipe.is_file()
            and admission.get('pilot_recipe_sha256') == sha(pilot_recipe))
        if not reviewed and not basic_ready:
            raise ValueError('Missing or changed scene preparation approval or basic admission')
        audits = [(str(p), sha(p)) for p in sorted((render/'groups').glob('*/audit.json'))]
        if not audits or len(audits) != status['counters']['completed'] + status['counters']['resumed']:
            raise ValueError('Rendered group count mismatch')
        match = None
        for receipt_path in sorted((root/'integrity_audits'/scene).glob('*/receipt.json')):
            receipt = read(receipt_path)
            snapshot = read(receipt_path.parent/'snapshot.json')
            if (receipt.get('state') == 'checked' and snapshot['manifest_sha256'] == sha(manifest)
                    and snapshot['audits'] == [list(x) for x in audits]):
                report = Path(receipt['report'])
                if sha(report) != receipt['report_sha256']:
                    raise ValueError('Changed integrity report')
                match = receipt
        if match is None:
            raise ValueError('No exact complete integrity audit: ' + scene)
        tasks.append(dict(scene=scene, manifest=str(manifest), audits=audits))
        reports.append(dict(scene=scene, state='checked', output=match['report'], output_sha256=match['report_sha256']))
    if not tasks:
        raise ValueError('No completed scenes')
    output.mkdir(parents=True)
    write(output/'control/config.json', config)
    write(output/'control/final_input_quality_policy.json', dict(
        version='continuation_final_input_v1', supervision='Per-group renderer contract; gt primary for v4',
        target='Unedited reconstruction reference', gt='Original physical camera exposure',
        keep=['appearance and lighting mismatch', 'minor edge defects', 'hidden deletion remnants', 'minor floating impression'],
        reject=['wrong identity', 'major geometry or exposure mismatch', 'visible severe double contour'],
        visual_review_required=True))
    write(output/'audit/snapshot.json', dict(root=str(output.resolve()), created=time.time(), tasks=tasks,
        excluded=[], incomplete=[], completed_groups=sum(len(t['audits']) for t in tasks)))
    write(output/'audit/status.json', dict(state='completed', results=reports))
    write(output/'preparation.json', dict(state='awaiting_final_output_visual_review', source_config=str(config_path),
        source_config_sha256=sha(config_path), scenes=[t['scene'] for t in tasks],
        training_quality_certified=False, published=False))
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--scenes', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tasks = prepare(args.config, args.scenes, args.output)
    print(json.dumps(dict(scenes=len(tasks), groups=sum(len(t['audits']) for t in tasks), published=False)))


if __name__ == '__main__':
    main()
