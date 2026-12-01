"""Verify all joint output files against source-reviewed rigid membership."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image,ImageChops,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,reserve
from tools.render_object_subsets_v9 import verified
from tools.capture_execution_membership import effective_frames


def verify(folder):
    folder=Path(folder).resolve();out=folder/'sequence_review';reserve(folder)
    assert not (out/'decisions.json').exists(), 'Preserve reviewed evidence'
    out.mkdir(exist_ok=True);digest=lru_cache(None)(sha)
    manifest=read(folder/'manifest.json');link=manifest['source_review']
    assert digest(link['path'])==link['sha256'];source=read(link['path'])
    assert source['source_membership_review_complete']
    expected={f['capture_group_key']:f for f in effective_frames(source)}
    status=read(folder/'pilot/status.json');assert status['state']=='finished_candidates'
    assert status['counters']['failed']==0
    recipe=read(folder/'pilot/recipe.json')
    assert recipe['manifest_sha256']==digest(folder/'manifest.json') and recipe['additional_subsets']==0
    assert recipe['captures_sha256']==digest(manifest['captures'])
    bundles={}
    for bundle in manifest['bundles']:
        plans={};members={}
        for m in bundle['members']:
            assert m['kind']=='rigid';p=read(m['plan']);t=p['instance_token'];key=p['capture_group_key']
            assert t not in plans;plans[t]=p
            motion_path=Path(m['motion'])/'manifest.json';motion=read(motion_path)
            assert motion['plan_sha256']==digest(m['plan'])
            assert len(p['rows'])==len(motion['rows'])==6
            assert len({r['sha256'] for r in motion['rows']})==1
            for row in motion['rows']:assert digest(row['path'])==row['sha256']
            members[t]=dict(plan_sha256=digest(m['plan']),motion_sha256=digest(motion_path))
        assert all(p['capture_group_key']==key for p in plans.values())
        assert set(plans)==set(expected[key]['source_qualified_instances'])
        assert key not in bundles;bundles[key]=(plans,members)
    assert set(bundles)==set(expected)
    paths=list((folder/'pilot/groups').glob('*/audit.json'));assert len(paths)==len(expected)
    groups=[];seen=set()
    for path in paths:
        a=read(path);assert verified(path.parent,a['recipe'])
        signature={(r['camera'],r['sample_data_token'],r['timestamp_us']) for r in a['views']}
        keys=[k for k,f in expected.items() if signature=={(r['camera'],r['sample_data_token'],r['timestamp_us']) for r in f['exposures']}]
        assert len(keys)==1;key=keys[0];assert key not in seen;seen.add(key)
        plans,members=bundles[key]
        assert set(a['instance_tokens'])==set(expected[key]['source_qualified_instances'])
        assert a['recipe']['members']==members
        for field in ['captures_sha256','checkpoint_sha256','config_sha256','code_sha256','local_edit_envelope']:
            assert a['recipe']['scene_identity'][field]==recipe[field]
        files=0
        for view in a['views']:
            assert (view['width'],view['height'])==(1600,900)
            for entry in view['files'].values():
                with Image.open(path.parent/entry['path']) as im:assert im.size==(1600,900);im.load()
                files+=1
            raw=next(r['source'] for r in expected[key]['exposures'] if r['camera']==view['camera'])
            with Image.open(raw) as raw_im,Image.open(path.parent/view['files']['gt']['path']) as gt:
                assert ImageChops.difference(raw_im.convert('RGB'),gt.convert('RGB')).getbbox() is None
        groups.append(dict(capture_group_key=key,timestamp_us=expected[key]['timestamp_us'],members=a['instance_tokens'],
            audit=dict(path=str(path),sha256=digest(path)),views_verified=len(a['views']),files_verified=files,gt_equals_raw=True))
    groups.sort(key=lambda g:g['timestamp_us']);panels=[]
    cameras=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']
    for label,g in [('start',groups[0]),('middle',groups[len(groups)//2]),('last',groups[-1])]:
        a=read(g['audit']['path']);canvas=Image.new('RGB',(1600,1440),'white');draw=ImageDraw.Draw(canvas)
        for i,c in enumerate(cameras):
            v=next(v for v in a['views'] if v['camera']==c);x,y=i%2*800,i//2*480
            draw.text((x+8,y+8),f'{c} input {v["timestamp_us"]}',fill='black')
            with Image.open(Path(g['audit']['path']).parent/v['files']['input']['path']) as im:canvas.paste(im.resize((800,450)),(x,y+30))
        p=out/f'six_{label}.jpg';canvas.save(p,quality=95);panels.append(dict(path=str(p),sha256=digest(p)))
    result=dict(groups=groups,captures=len(groups),views=sum(g['views_verified'] for g in groups),files=sum(g['files_verified'] for g in groups),
        source_membership=link,manifest=dict(path=str(folder/'manifest.json'),sha256=digest(folder/'manifest.json')),six_camera_panels=panels,
        exact_membership_and_source_gt_verified=True,visual_review_pending=True,retained_times_assigned=False)
    write(out/'verification.json',result);return dict(captures=result['captures'],views=result['views'],files=result['files'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',required=True,type=Path);a=p.parse_args();print(verify(a.folder))
