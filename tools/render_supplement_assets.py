"""Render review evidence for generated pilot assets; never publish or certify."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def selected_generated_rows(state, indices=None):
    rows=[row for row in state['assets'] if row['status']=='generated']
    assert len({r['item_index'] for r in rows})==len(rows),'Duplicate generated item index'
    if indices is None:return rows
    assert len(set(indices))==len(indices),'Repeated preview index'
    assert set(indices)<={r['item_index'] for r in rows},'Only completed assets may be previewed'
    return [r for r in rows if r['item_index'] in set(indices)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--wait-seconds',type=int,default=0)
    p.add_argument('--item-indices',type=int,nargs='+',help='Disjoint completed-asset preview shard')
    p.add_argument('--summary',type=Path,help='Separate summary for a disjoint preview shard')
    a=p.parse_args()
    sys.path.insert(0,'/mnt/ojc/pre_flux_pipeline')
    from asset_extraction.export import canonicalize_raw,render_evidence
    deadline=time.monotonic()+a.wait_seconds
    a.output.mkdir(parents=True,exist_ok=True)
    while True:
        state=json.loads(a.generation.read_text())
        done=[]
        for row in selected_generated_rows(state,a.item_indices):
            directory=a.output/f"asset_{row['item_index']:05d}"
            directory.mkdir(exist_ok=True)
            canonical_path=directory/'axis.json'
            if canonical_path.exists():
                canonical=json.loads(canonical_path.read_text())
            else:
                if hashlib.sha256(Path(row['raw_path']).read_bytes()).hexdigest()!=row['raw_sha256']:
                    raise ValueError('Generated payload changed')
                canonical=canonicalize_raw(row['raw_path'],directory/'axis.ply',route=row['route'],category=row['category'])
                canonical['raw_sha256']=row['raw_sha256']
                canonical['sha256']=hashlib.sha256(Path(canonical['canonical_path']).read_bytes()).hexdigest()
                canonical_path.write_text(json.dumps(canonical,indent=2)+'\n')
            if canonical['raw_sha256']!=row['raw_sha256'] or hashlib.sha256(Path(canonical['canonical_path']).read_bytes()).hexdigest()!=canonical['sha256']:
                raise ValueError('Review payload changed')
            if not (directory/'renders/render.json').exists():
                print('Rendering',row['obj_id'],flush=True)
                render_evidence(canonical['canonical_path'],directory/'renders',size=320)
            done.append(dict(obj_id=row['obj_id'],directory=str(directory),status='pending_visual_heading_and_insertion_review'))
        (a.summary or a.output/'summary.json').write_text(json.dumps(dict(assets=done,approved=0),indent=2)+'\n')
        if a.item_indices is not None:return
        if len(done)==len(state['assets']) or state.get('status')=='incomplete':return
        if time.monotonic()>=deadline:return
        time.sleep(10)


if __name__=='__main__':main()
