import hashlib
from tools.asset_version_exclusions import excluded_version


def test_explicit_exclusion_preserves_other_instances_scenes_and_payload_versions(tmp_path):
    asset=tmp_path/'asset.ply';asset.write_bytes(b'rejected geometry')
    rules=[dict(scene='scene-0070',asset_id='truck',instance_token='one',
                asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest())]
    assert excluded_version('scene-0070','truck','one',asset,rules)==rules[0]
    assert excluded_version('scene-0070','alias','one',asset,rules)==rules[0]
    assert excluded_version('scene-0070','other','two',asset,rules) is None
    assert excluded_version('scene-0071','truck','one',asset,rules) is None
    asset.write_bytes(b'different corrected payload')
    assert excluded_version('scene-0070','truck','one',asset,rules) is None
