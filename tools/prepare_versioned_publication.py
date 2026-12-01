"""Freeze audited old and delta batches together; never render or publish them."""
import argparse
import json
from pathlib import Path
import time

from tools.prepare_continuation_publication import read, sha, write


def prepare(config_path, sources, output):
    config_path, output = Path(config_path), Path(output)
    if output.exists():
        raise ValueError('Use a new immutable snapshot directory')
    config = read(config_path)
    from tools.full_frame_inventory import HISTORICAL_EXCLUSIONS
    excluded = set(HISTORICAL_EXCLUSIONS) | set(config.get('excluded_scenes', []))
    scenes = {}
    for source in sources:
        manifest, render, receipt_path = (Path(source[k]) for k in ('manifest', 'render', 'receipt'))
        status, receipt = read(render/'status.json'), read(receipt_path)
        if status.get('state') not in ('finished_candidates', 'finished_with_failures'):
            raise ValueError('Unfinished render')
        spec = read(manifest)
        report_path = Path(receipt['report'])
        if receipt.get('state') != 'checked' or sha(report_path) != receipt['report_sha256']:
            raise ValueError('Missing or changed integrity report')
        report, snapshot = read(report_path), read(receipt_path.parent/'snapshot.json')
        scene = report['scene']
        if scene in excluded:
            raise ValueError('Excluded scene: ' + scene)
        audits = [[str(p), sha(p)] for p in sorted((render/'groups').glob('*/audit.json'))]
        if not audits or len(audits) != status['counters']['completed'] + status['counters']['resumed']:
            raise ValueError('Rendered group count mismatch')
        if (snapshot['manifest_sha256'] != sha(manifest) or snapshot['audits'] != audits
                or report['manifest_sha256'] != sha(manifest)):
            raise ValueError('Integrity snapshot does not match current source')
        results = {row['audit']: row for row in report['results']}
        if len(results) != len(report['results']) or set(results) != {p for p, _ in audits}:
            raise ValueError('Integrity report coverage mismatch')
        identity = {k: report[k] for k in ('scene', 'checkpoint_sha256', 'config_sha256')}
        dest = scenes.setdefault(scene, dict(identity=identity, spec=spec, bundles={}, audits={}, results={}, sources=[]))
        if dest['identity'] != identity:
            raise ValueError('Cannot combine different scene reconstruction versions')
        plans = {}
        for bundle in spec['bundles']:
            for member in bundle['members']:
                plan = Path(member['plan'])
                plans[sha(plan)] = read(plan)['instance_token']
            # This manifest is a publication index only, not a render recipe.
            key = json.dumps(bundle, sort_keys=True)
            dest['bundles'][key] = bundle
        for p, digest in audits:
            if results[p]['audit_sha256'] != digest:
                raise ValueError('Changed group evidence')
            audit = read(Path(p))
            if audit['scene'] != scene:
                raise ValueError('Wrong group scene')
            for token, member in audit['recipe']['members'].items():
                if plans.get(member['plan_sha256']) != token:
                    raise ValueError('Missing or changed source plan')
            if p in dest['audits'] and (dest['audits'][p] != digest or dest['results'][p] != results[p]):
                raise ValueError('Conflicting repeated evidence')
            dest['audits'][p], dest['results'][p] = digest, results[p]
        dest['sources'].append(dict(manifest=str(manifest), manifest_sha256=sha(manifest),
            receipt=str(receipt_path), receipt_sha256=sha(receipt_path),
            report=str(report_path), report_sha256=sha(report_path), render=str(render),
            render_state=status['state'], failed_groups_not_included=status['counters'].get('failed', 0)))
    if not scenes:
        raise ValueError('No audited sources')
    tasks, reports = [], []
    for scene, row in sorted(scenes.items()):
        folder = output/'sources'/scene
        manifest = folder/'manifest.json'
        write(manifest, dict(row['spec'], bundles=list(row['bundles'].values()), publication_only=True))
        report = folder/'report.json'
        write(report, dict(row['identity'], manifest=str(manifest), manifest_sha256=sha(manifest),
            results=list(row['results'].values()), source_evidence=row['sources'],
            training_quality_certified=False, audit_mode='combined_previously_audited_sources'))
        tasks.append(dict(scene=scene, manifest=str(manifest), audits=sorted(row['audits'].items())))
        reports.append(dict(scene=scene, state='checked', output=str(report), output_sha256=sha(report)))
    write(output/'control/config.json', config)
    write(output/'control/final_input_quality_policy.json', dict(version='versioned_publication_v1',
        keep=['appearance mismatch', 'minor edge defects', 'hidden removal remnants', 'minor floating impression'],
        reject=['wrong identity', 'major geometry or time mismatch', 'severe visible double contour'],
        visual_review_required=True, supervision='Original per-group contract; no target or time changes'))
    write(output/'audit/snapshot.json', dict(root=str(output.resolve()), created=time.time(), tasks=tasks,
        excluded=[], incomplete=[], completed_groups=sum(len(t['audits']) for t in tasks)))
    write(output/'audit/status.json', dict(state='completed', results=reports))
    write(output/'preparation.json', dict(state='awaiting_final_output_visual_review', published=False,
        training_quality_certified=False, scenes=sorted(scenes), source_config_sha256=sha(config_path)))
    return tasks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tasks = prepare(args.config, read(args.sources), args.output)
    print(json.dumps(dict(scenes=len(tasks), groups=sum(len(t['audits']) for t in tasks), published=False)))
