"""Recover omitted source references from original export logs, without approving quality."""
import argparse
import copy
import hashlib
import json
from pathlib import Path


def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(d,indent=2)+'\n')


def recover(inventory_path, output):
    if output.exists(): raise ValueError('Use a new recovery directory')
    inventory=read(inventory_path); cache={}; assets=[]; failures=[]; provenance=[]
    for asset in inventory['assets']:
        if asset.get('kind')!='rigid' or not asset.get('identity_verified'):continue
        folder=Path(asset['asset_path']).parent
        try:
            metadata=read(folder/'asset.json'); source=read(folder/'source_camera.json')
            if source.get('real_images'):continue
            original=Path(metadata['provenance']['source_image'])
            if original.parent.name!='images' or original.parent.parent.name!='merged':
                raise ValueError('No supported original export-log location')
            run=original.parent.parent.parent
            log=run/'scenes'/asset['scene']/'logs/export_items_full.json'
            if log not in cache:
                entries=read(log)
                if not isinstance(entries,list):raise ValueError('Unsupported export-log schema')
                indexed={}
                for entry in entries:indexed.setdefault(entry['asset_id'],[]).append(entry)
                cache[log]=(indexed,sha(log))
            indexed,log_sha=cache[log]
            identifier=source['candidate_id']; matches=indexed.get(identifier,[])
            if len(matches)!=1:raise ValueError('Ambiguous or missing original candidate')
            entry=matches[0]; archived=entry['source']
            for k in ('scene_id','camera_name','source_image'):
                if archived[k]!=source[k]:raise ValueError('Archive source differs: '+k)
            if any(abs(float(a)-float(b))>.01 for a,b in zip(archived['bbox_xyxy'],source['bbox_xyxy'])):
                raise ValueError('Archive source box differs')
            expected='nuscenes:'+asset['scene']+':'+asset['instance_token']
            if source.get('production_identity',{}).get('native_id')!=expected:
                raise ValueError('Official identity mismatch')
            payload=Path(asset['asset_path']).resolve()
            if sha(payload)!=asset['source_revision']:raise ValueError('Payload revision changed')
            refs=copy.deepcopy(entry.get('real_images',[]))
            if not refs:raise ValueError('Archive also has no real references')
            proofs=[]
            for ref in refs:
                rgba=Path(ref['rgba_path']);real=Path(ref['source_image'])
                if sha(rgba)!=ref['sha256']:raise ValueError('Archived segmentation hash mismatch')
                proofs.append(dict(rgba=str(rgba),rgba_sha256=sha(rgba),source=str(real),source_sha256=sha(real)))
                ref['source_sha256']=sha(real)
            dest=output/'bindings'/hashlib.sha256(asset['asset_id'].encode()).hexdigest()[:24]
            updated=dict(source,real_images=refs)
            receipt=dict(asset_id=asset['asset_id'],original_binding=str(folder),original_source_sha256=sha(folder/'source_camera.json'),
                export_log=str(log),export_log_sha256=log_sha,original_entry_sha256=hashlib.sha256(json.dumps(entry,sort_keys=True).encode()).hexdigest(),
                payload=str(payload),payload_sha256=sha(payload),references=proofs,quality_approved=False,
                scope='Restored archived segmentation provenance only; source and final insertion quality remain unapproved')
            write(dest/'asset.json',metadata);write(dest/'source_camera.json',updated);write(dest/'binding_receipt.json',receipt)
            (dest/'asset.ply').symlink_to(payload)
            assets.append(dict(asset,asset_path=str((dest/'asset.ply').absolute()),binding_receipt=str((dest/'binding_receipt.json').absolute()),source_view_count=len(refs)))
            provenance.append(dict(asset_id=asset['asset_id'],scene=asset['scene'],references=len(refs),legacy_vlm_status=entry.get('vlm_status'),legacy_vlm=entry.get('vlm'),quality_approved=False))
        except (OSError,KeyError,ValueError,TypeError) as e:
            failures.append(dict(asset_id=asset['asset_id'],error=str(e)))
    write(output/'inventory.json',dict(inventory,assets=assets))
    report=dict(restored=len(assets),scenes=len({a['scene'] for a in assets}),references=sum(a['source_view_count'] for a in assets),
        records=provenance,failures=failures,quality_approved=False,source_inventory_sha256=sha(inventory_path))
    write(output/'recovery.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=recover(a.inventory,a.output);print(json.dumps({k:r[k] for k in ('restored','scenes','references','quality_approved')}))
