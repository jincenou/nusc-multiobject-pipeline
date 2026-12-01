import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from snapshot_rigid_bindings import snapshot


def fixture(tmp_path):
    library = tmp_path/'library'
    library.mkdir()
    payload = library/'released.ply'
    payload.write_bytes(b'canonical gaussian payload')
    (library/'source.jpg').write_bytes(b'physical exposure')
    (library/'mask.png').write_bytes(b'alpha observation')
    sha = lambda p: hashlib.sha256((library/p).read_bytes()).hexdigest()
    record = dict(uid='nuscenes:scene-1:asset', source_path='released.ply',
                  canonical=dict(sha256=sha('released.ply')),
                  provenance=dict(source=dict(camera_name='front'), real_images=[dict(
                      source_image='source.jpg', rgba_path='mask.png', sha256=sha('mask.png'),
                      quality_review=dict(source_sha256=sha('source.jpg')))]))
    return library, record, tmp_path/'run/binding'


def test_binding_preserves_payload_and_resolves_evidence(tmp_path):
    library, record, destination = fixture(tmp_path)
    path = snapshot(record, library, destination, 'catalogue-sha')
    assert path.is_symlink() and path.resolve() == library/'released.ply'
    source = json.loads((destination/'source_camera.json').read_text())
    assert source['real_images'][0]['source_image'] == str(library/'source.jpg')
    assert snapshot(record, library, destination, 'catalogue-sha') == path
    (destination/'asset.json').write_text('{}')
    with pytest.raises(ValueError, match='Existing binding differs'):
        snapshot(record, library, destination, 'catalogue-sha')


@pytest.mark.parametrize('changed,match', [('released.ply', 'Canonical payload'),
                                          ('mask.png', 'Source alpha'),
                                          ('source.jpg', 'Source image')])
def test_rejects_modified_payload_or_evidence(tmp_path, changed, match):
    library, record, destination = fixture(tmp_path)
    (library/changed).write_bytes(b'changed')
    with pytest.raises(ValueError, match=match):
        snapshot(record, library, destination, 'catalogue-sha')
    assert not destination.exists()
