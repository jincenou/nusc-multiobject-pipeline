from pathlib import Path
import pytest
from tools.recover_archived_real_references import recover,write,sha,read


def fixture(root):
    run=root/'archive';folder=root/'binding';raw=root/'raw.jpg';rgba=root/'mask.png'
    raw.write_bytes(b'raw');rgba.write_bytes(b'rgba')
    source=dict(candidate_id='asset',scene_id='scene-test',camera_name='front',source_image=str(raw),bbox_xyxy=[1,2,3,4],production_identity=dict(native_id='nuscenes:scene-test:token'),real_images=[])
    write(folder/'source_camera.json',source)
    write(folder/'asset.json',dict(provenance=dict(source_image=str(run/'merged/images/asset.jpg'))))
    payload=folder/'asset.ply';payload.write_bytes(b'payload')
    entry=dict(asset_id='asset',source=source,real_images=[dict(rgba_path=str(rgba),sha256=sha(rgba),source_image=str(raw))])
    write(run/'scenes/scene-test/logs/export_items_full.json',[entry])
    inv=root/'inventory.json';write(inv,dict(assets=[dict(kind='rigid',identity_verified=True,asset_id='asset',asset_path=str(payload),scene='scene-test',instance_token='token',source_revision=sha(payload))]))
    return inv,rgba,folder


def test_restore_provenance_does_not_approve_or_mutate_library(tmp_path):
    inv,rgba,folder=fixture(tmp_path);before=sha(folder/'source_camera.json')
    out=tmp_path/'recovered';result=recover(inv,out)
    assert result['restored']==1 and not result['quality_approved']
    assert sha(folder/'source_camera.json')==before
    asset=read(out/'inventory.json')['assets'][0]
    assert Path(asset['asset_path']).resolve()==folder/'asset.ply'
    assert not read(Path(asset['binding_receipt']))['quality_approved']


def test_changed_original_segmentation_is_not_recovered(tmp_path):
    inv,rgba,folder=fixture(tmp_path);rgba.write_bytes(b'changed')
    result=recover(inv,tmp_path/'recovered')
    assert result['restored']==0
    assert 'hash mismatch' in result['failures'][0]['error']
