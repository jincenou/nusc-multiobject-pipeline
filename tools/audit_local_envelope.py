"""Compare an experimental local edit with its immutable original render.

This checks unchanged capture/asset evidence and background preservation, not
whether the original object is visually absent inside the edited region.
"""
import argparse
import hashlib
import json
from pathlib import Path


def equivalent_motion_manifests(original, regenerated):
    """Paths may move; identity, exposure and exact exported arrays may not."""
    for key in ['plan_sha256','runtime_source_hashes','point_selection']:
        if original.get(key)!=regenerated.get(key):raise ValueError('Changed motion binding '+key)
    before={r['camera']:r for r in original['rows']};after={r['camera']:r for r in regenerated['rows']}
    if len(before)!=6 or len(original['rows'])!=6 or len(regenerated['rows'])!=6 or set(before)!=set(after):
        raise ValueError('Changed motion camera set')
    for camera,row in before.items():
        for key in ['timestamp_us','asset_frame','sha256','gaussians','sh_degree']:
            if row[key]!=after[camera][key]:raise ValueError('Regenerated motion changed '+camera+' '+key)


def compare(original, edited):
    import numpy as np
    from PIL import Image
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    old=json.loads((original/'audit.json').read_text())
    new=json.loads((edited/'audit.json').read_text())
    if not new.get('local_edit_envelope'):raise ValueError('Not a local-envelope render')
    for key in ['plan_sha256','scene','instance_token','checkpoint']:
        if old[key]!=new[key]:raise ValueError('Changed source '+key)
    # Earlier candidates predate the manifest hash field; verify the actual
    # original manifest instead of treating the missing field as evidence.
    manifest_sha=digest(original.parent/'motion/manifest.json')
    if old.get('motion_manifest_sha256',manifest_sha)!=manifest_sha:
        raise ValueError('Changed source motion manifest')
    if new['motion_manifest_sha256']!=manifest_sha:
        regenerated=edited.parent/'motion/manifest.json'
        if digest(regenerated)!=new['motion_manifest_sha256']:raise ValueError('Changed regenerated motion manifest')
        equivalent_motion_manifests(json.loads((original.parent/'motion/manifest.json').read_text()),json.loads(regenerated.read_text()))
    old_views={v['camera']:v for v in old['views']}
    if len(new['views'])!=6 or set(old_views)!={v['camera'] for v in new['views']}:raise ValueError('Incomplete cameras')
    results=[]
    def pixels(path):
        with Image.open(path) as im:return np.asarray(im).copy()
    for view in new['views']:
        name=view['camera'];prior=old_views[name]
        for key in ['sample_data_token','timestamp_us','world_from_native','asset_frame','restoration_max_error']:
            if prior[key]!=view[key]:raise ValueError('Changed exposure/asset geometry '+key)
        if view['restoration_max_error']!=0:raise ValueError('Target restoration failed')
        for root,entry in [(original,prior),(edited,view)]:
            for file in entry['files'].values():
                if digest(root/file['path'])!=file['sha256']:raise ValueError('Changed image '+file['path'])
        for suffix in ['target','gt','alpha','native_actor_alpha']:
            if digest(original/f'{name}_{suffix}.png')!=digest(edited/f'{name}_{suffix}.png'):
                raise ValueError('Changed native/asset evidence '+suffix)
        full=edited/f'{name}_full_removed.png';mask_file=edited/f'{name}_edit_envelope.png'
        envelope=view['removal_envelope']
        if digest(full)!=envelope['full_removed_sha256'] or digest(full)!=digest(original/f'{name}_removed.png'):
            raise ValueError('Full native removal changed')
        if digest(mask_file)!=envelope['envelope_sha256']:raise ValueError('Changed edit mask')
        mask=pixels(mask_file);alpha=pixels(edited/f'{name}_alpha.png')
        target=pixels(edited/f'{name}_target.png');removed=pixels(edited/f'{name}_removed.png')
        rgb=pixels(edited/f'{name}_input.png');previous=pixels(original/f'{name}_input.png')
        outside=mask==0
        if int((mask>0).sum())!=envelope['affected_pixels']:raise ValueError('Envelope support mismatch')
        if np.any((removed!=target).any(-1)&outside):raise ValueError('Background edited outside envelope')
        # Fully covered pixels must retain the actual actor-deleted scene.
        if np.any((removed!=pixels(full)).any(-1)&(mask==255)):raise ValueError('Interior removal changed')
        difference=np.abs(rgb.astype(np.int16)-target.astype(np.int16)).max(-1)
        no_asset=outside&(alpha==0)
        # An alpha rounded to zero can contribute less than one RGB byte.
        maximum=int(difference[no_asset].max()) if no_asset.any() else 0
        if maximum>1:raise ValueError('Unrelated view/pixels altered beyond quantization')
        if view['alpha_mass_projected']==0 and envelope['affected_pixels']==0 and np.any(rgb!=target):
            raise ValueError('No-edit physical view differs from target')
        results.append(dict(camera=name,sample_data_token=view['sample_data_token'],
            target_and_gt_unchanged=True,asset_alpha_unchanged=True,
            original_changed_pixels=int((previous!=target).any(-1).sum()),
            edited_changed_pixels=int((rgb!=target).any(-1).sum()),
            envelope_pixels=envelope['affected_pixels'],outside_removed_changed_pixels=0,
            outside_no_asset_max_rgb_byte_error=maximum))
    return dict(status='passed_background_and_capture_checks',original=str(original),edited=str(edited),
        original_audit_sha256=digest(original/'audit.json'),edited_audit_sha256=digest(edited/'audit.json'),
        training_quality_certified=False,limitation='Removal completeness and occlusion inside the envelope require visual review',views=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--edited',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=compare(a.original,a.edited)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],views=len(result['views']))))


if __name__=='__main__':main()
