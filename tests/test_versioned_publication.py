import json
import pytest
from tools.prepare_continuation_publication import read, sha, write
from tools.prepare_versioned_publication import prepare


def source(root, tag, checkpoint='same'):
    folder = root/tag
    plan = folder/'plan.json'; write(plan, dict(instance_token='instance'))
    manifest = folder/'manifest.json'
    write(manifest, dict(bundles=[dict(members=[dict(kind='rigid', plan=str(plan))])]))
    render = folder/'render'
    audit = render/'groups/g/audit.json'
    write(audit, dict(scene='scene-0018', temporal=dict(variant=tag),
        recipe=dict(members={'instance': dict(plan_sha256=sha(plan))})))
    write(render/'status.json', dict(state='finished_candidates', counters=dict(completed=1,resumed=0,failed=0)))
    report = folder/'integrity/report.json'
    write(report, dict(scene='scene-0018', manifest_sha256=sha(manifest), checkpoint_sha256=checkpoint,
        config_sha256='config', results=[dict(audit=str(audit),audit_sha256=sha(audit),status='checked')]))
    write(report.parent/'snapshot.json', dict(manifest_sha256=sha(manifest),audits=[[str(audit),sha(audit)]]))
    receipt=report.parent/'receipt.json'
    write(receipt,dict(state='checked',report=str(report),report_sha256=sha(report)))
    return dict(manifest=str(manifest),render=str(render),receipt=str(receipt))


def test_merges_old_and_delta_without_changing_originals(tmp_path):
    config=tmp_path/'config.json';write(config,{})
    old,new=source(tmp_path,'old'),source(tmp_path,'delta')
    before={str(p):sha(p) for p in tmp_path.rglob('*.json')}
    out=tmp_path/'frozen';tasks=prepare(config,[old,new,old],out)
    assert len(tasks)==1 and len(tasks[0]['audits'])==2
    assert len(read(out/'sources/scene-0018/report.json')['source_evidence'])==3
    assert all(sha(__import__('pathlib').Path(p))==h for p,h in before.items())
    assert not read(out/'preparation.json')['published']
    assert read(out/'sources/scene-0018/manifest.json')['publication_only']


def test_partial_failure_retains_exact_audited_successes_only(tmp_path):
    from pathlib import Path
    config=tmp_path/'config.json';write(config,{})
    item=source(tmp_path,'partial')
    write(Path(item['render'])/'status.json', dict(state='finished_with_failures',
          counters=dict(completed=1,resumed=0,failed=4)))
    out=tmp_path/'frozen';tasks=prepare(config,[item],out)
    assert len(tasks[0]['audits'])==1
    evidence=read(out/'sources/scene-0018/report.json')['source_evidence'][0]
    assert evidence['failed_groups_not_included']==4
    assert not read(out/'preparation.json')['published']


@pytest.mark.parametrize('fault',['checkpoint','plan','group','running','report'])
def test_rejects_stale_or_incompatible_batches(tmp_path,fault):
    config=tmp_path/'config.json';write(config,{})
    old,new=source(tmp_path,'old'),source(tmp_path,'delta',checkpoint='different' if fault=='checkpoint' else 'same')
    from pathlib import Path
    if fault=='plan':write(tmp_path/'delta/plan.json',dict(instance_token='different'))
    if fault=='group':write(Path(new['render'])/'groups/g/audit.json',{})
    if fault=='running':write(Path(new['render'])/'status.json',dict(state='running'))
    if fault=='report':write(tmp_path/'delta/integrity/report.json',{})
    with pytest.raises(ValueError):prepare(config,[old,new],tmp_path/'frozen')
    assert not (tmp_path/'frozen').exists()
