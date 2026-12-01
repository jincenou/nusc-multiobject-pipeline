"""Audit independent captures together and append their unchanged contracts once."""
from contextlib import ExitStack
import copy
import fcntl
from pathlib import Path
import time

from tools.source_screening_state import read, write, sha, reserve, commit_clips, validate_plan
from tools.save_completed_rigid_clip import completed_render, latest_production, publish_validated, link, ROOT
from tools.batched_singleframe_execution import merged_manifest

PASS = 'final_input_evidence_pass_pending_visual_review'


def combine(rows):
    if len(rows) == 1:
        return copy.deepcopy(rows[0]['manifest'])
    return merged_manifest([r['manifest'] for r in rows])


def evidence(row):
    return dict(manifest=link(row['folder']/'manifest.json'), audits=[link(p) for p in row['paths']])


def restore_receipts(production, receipt):
    """Recover receipts after a completed publication, without moving current."""
    if sha(receipt['publication']['path']) != receipt['publication']['sha256']:
        raise ValueError('Batch publication evidence changed')
    saved = {}
    for ref in receipt['clip_refs']:
        if sha(ref['path']) != ref['sha256']:
            raise ValueError('Published capture contract changed')
        clip = read(ref['path']); folder = Path(ref['path']).parent
        value = dict(state='saved', publication=link(production/'publication.json'),
                     new_groups=len(clip['captures']), shared_publication=True)
        path = folder/'save_receipt.json'
        if path.exists() and read(path) != value:
            raise ValueError('Existing capture save receipt changed')
        if not path.exists(): write(path, value)
        saved[str(folder)] = dict(value, dataset_version=receipt['dataset_version'])
    return saved


def save_batch(folders, batch, previous, production, dataset):
    folders = [Path(p).resolve() for p in folders]
    batch, production, dataset = [Path(p).resolve() for p in (batch, production, dataset)]
    if not 2 <= len(folders) <= 10 or len(set(folders)) != len(folders):
        raise ValueError('Expected two to ten distinct singleframe folders')
    reserve(dataset)
    with ExitStack() as stack:
        for folder in sorted(folders):
            lock = stack.enter_context((folder/'.pipeline.lock').open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        request = dict(folders=[str(p) for p in folders], manifests=[link(p/'manifest.json') for p in folders])
        binding = batch/'save_evidence/request.json'
        if binding.exists() and read(binding) != request:
            raise ValueError('Batch save request changed')
        if not binding.exists(): write(binding, request)
        if (production/'publication.json').exists():
            receipt = read(production/'publication.json')
            outcome = read(batch/'save_evidence/accepted.json')
            if {Path(r['path']).parent for r in receipt['clip_refs']} != {Path(p) for p in outcome['accepted']}:
                raise ValueError('Published batch does not match accepted capture set')
            return dict(saved=restore_receipts(production, receipt), deferred=outcome['deferred'])
        if any((p/'save_receipt.json').exists() for p in folders):
            raise ValueError('Already saved captures must use the ordinary reuse path')
        rows=[]; deferred={}
        for folder in folders:
            try:
                row=completed_render(folder)
                if len(row['contract']['captures']) != 1:
                    raise ValueError('Temporal clips retain their own saving path')
                rows.append(row)
            except Exception as error:
                deferred[str(folder)]=dict(reason=str(error), error_type=type(error).__name__)
        if not rows: return dict(saved={}, deferred=deferred)
        ledgers={r['spec']['retained_times_ledger'] for r in rows}
        if len(ledgers)!=1: raise ValueError('Batch must share one capture ledger')
        validate_plan([r['contract'] for r in rows])
        manifest=combine(rows); manifest_path=batch/'save_evidence/manifest.json'
        if manifest_path.exists() and read(manifest_path)!=manifest:
            raise ValueError('Audited batch manifest changed')
        if not manifest_path.exists(): write(manifest_path,manifest)
        paths=[p for r in rows for p in r['paths']]
        expected=dict(manifest=link(manifest_path),audits=[link(p) for p in paths])
        integrity=batch/'save_evidence/integrity.json'; input_binding=batch/'save_evidence/input_binding.json'
        if input_binding.exists() and read(input_binding)!=expected:
            raise ValueError('Batch integrity input evidence changed')
        if not input_binding.exists(): write(input_binding,expected)
        if integrity.exists(): report=read(integrity)
        else:
            # Expensive CPU metadata/image checks must not hold the append lock.
            from tools.audit_subset_locality import audit
            report=audit(manifest_path,paths,ROOT/'experiments/full_frame_20261124/source',integrity,final_input_only=True)
        results={str(Path(r['audit']).resolve()):r for r in report['results']}
        if len(results)!=len(paths) or set(results)!={str(p.resolve()) for p in paths}:
            raise ValueError('Audit results do not match the complete batch')
        good=[]
        for row in rows:
            selected=[results[str(p.resolve())] for p in row['paths']]
            if any(r['audit_sha256']!=sha(r['audit']) for r in selected):
                raise ValueError('Audited output evidence changed')
            if any(r['status']!=PASS for r in selected):
                deferred[str(row['folder'])]=dict(reason='Output integrity failed; whole capture preserved',results=selected)
                continue
            per_report=copy.deepcopy(report)
            per_report.update(manifest=str(row['folder']/'manifest.json'),manifest_sha256=sha(row['folder']/'manifest.json'),
                              results=selected,shared_integrity=link(integrity))
            per_path=row['folder']/'save_evidence/integrity.json'
            per_binding=row['folder']/'save_evidence/input_binding.json'
            if per_path.exists():
                if read(per_binding)!=evidence(row): raise ValueError('Existing individual evidence changed')
                prior=read(per_path)
                if len(prior['results'])!=len(selected) or any(r['status']!=PASS for r in prior['results']):
                    raise ValueError('Existing individual integrity did not pass')
            else:
                write(per_binding,evidence(row));write(per_path,per_report)
            row['binding']=evidence(row);row['integrity']=per_path;good.append(row)
        dataset.mkdir(parents=True,exist_ok=True)
        with (dataset/'.append.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            reserve(dataset)
            accepted=[]
            for row in good:
                try:
                    current=completed_render(row['folder'])
                    if evidence(current)!=row['binding']: raise ValueError('Capture changed during integrity checking')
                    accepted.append(row)
                except Exception as error:
                    deferred[str(row['folder'])]=dict(reason=str(error),error_type=type(error).__name__)
            write(batch/'save_evidence/accepted.json',dict(accepted=[str(r['folder']) for r in accepted],deferred=deferred))
            if not accepted: return dict(saved={},deferred=deferred)
            previous=latest_production(dataset,previous)
            retained=[];clip_paths=[]
            for row in accepted:
                clip=dict(row['contract'],render_completion=link(row['folder']/'pilot_receipt.json'),
                    output_integrity=link(row['integrity']),status='completed_output_saved_without_new_visual_review')
                path=row['folder']/'retained_clip.json'
                if path.exists() and read(path)!=clip: raise ValueError('Retained capture changed')
                if not path.exists(): write(path,clip)
                retained.append(clip);clip_paths.append(path)
            accepted_manifest=combine(accepted); accepted_path=batch/'save_evidence/accepted_manifest.json'
            write(accepted_path,accepted_manifest)
            paths=[p for r in accepted for p in r['paths']]
            accepted_report=copy.deepcopy(report)
            accepted_report.update(manifest=str(accepted_path),manifest_sha256=sha(accepted_path),
                results=[results[str(p.resolve())] for p in paths],shared_integrity=link(integrity))
            accepted_integrity=batch/'save_evidence/accepted_integrity.json';write(accepted_integrity,accepted_report)
            ledger=commit_clips(next(iter(ledgers)),retained)
            receipt=publish_validated(batch,previous,production,dataset,accepted_manifest,accepted_report,paths,
                                      accepted_integrity,ledger,clip_paths)
            saved=restore_receipts(production,receipt)
        outcome=dict(saved=saved,deferred=deferred,finished=time.time(),one_publication=True)
        write(batch/'save_evidence/outcome.json',outcome)
        return outcome
