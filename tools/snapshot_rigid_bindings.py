"""Freeze consolidated rigid metadata for the package-based production reader.

Payloads stay in the shared library. The local symlink, metadata and receipt
form a production binding, not another asset release or quality approval.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from prepare_reconstruction import write


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def snapshot(record, library, destination, catalogue_sha256):
    library = library.resolve()
    payload = (library / record['source_path']).resolve()
    if not payload.is_relative_to(library):
        raise ValueError('Payload escapes the asset library')
    actual = digest(payload)
    if actual != record['canonical']['sha256']:
        raise ValueError('Canonical payload hash mismatch; re-admit this revision')
    source = copy.deepcopy(record['provenance']['source'])
    source['real_images'] = copy.deepcopy(record['provenance'].get('real_images', []))
    # Consolidated catalogue reference paths are library-relative or absolute.
    # Freeze absolute paths so the worker cannot reinterpret them under its run.
    evidence = {}
    for ref in source['real_images']:
        for key in ('source_image', 'rgba_path'):
            path = (library / ref[key]).resolve()
            ref[key] = str(path)
            evidence[str(path)] = digest(path)
        if evidence[ref['rgba_path']] != ref['sha256']:
            raise ValueError('Source alpha differs from the asset receipt')
        expected = ref.get('quality_review', {}).get('source_sha256')
        if expected and evidence[ref['source_image']] != expected:
            raise ValueError('Source image differs from the reviewed exposure')
    metadata = copy.deepcopy(record)
    metadata['source_path'] = 'asset.ply'
    metadata['canonical']['canonical_path'] = 'asset.ply'
    receipt = dict(asset_id=record['uid'], catalogue_sha256=catalogue_sha256,
                   record_sha256=canonical(record), payload=str(payload),
                   payload_sha256=actual, evidence_sha256=evidence,
                   quality_approved=False,
                   scope='Frozen library binding only; official identity and geometry admission remain required')
    if destination.exists():
        if (json.loads((destination/'binding_receipt.json').read_text()) != receipt
                or json.loads((destination/'asset.json').read_text()) != metadata
                or json.loads((destination/'source_camera.json').read_text()) != source
                or (destination/'asset.ply').resolve() != payload):
            raise ValueError('Existing binding differs; use a new run')
    else:
        destination.mkdir(parents=True)
        (destination/'asset.ply').symlink_to(payload)
        write(destination/'asset.json', metadata)
        write(destination/'source_camera.json', source)
        write(destination/'binding_receipt.json', receipt)
    return destination/'asset.ply'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library', type=Path, required=True)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--selection', type=Path, required=True, help='JSON array of officially verified rigid asset IDs')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    catalogue = a.library/'manifests/asset_library_rigid.json'
    # One read gives a consistent snapshot even while another publisher runs.
    data = catalogue.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    records = {r['uid']: r for r in json.loads(data)['assets']}
    inventory = json.loads(a.inventory.read_text())
    selected = set(json.loads(a.selection.read_text()))
    found, results, failures = set(), [], []
    for row in inventory['assets']:
        if row['asset_id'] not in selected or row['kind'] != 'rigid':
            continue
        found.add(row['asset_id'])
        try:
            if not row['identity_verified']:
                raise ValueError('Official identity was not verified')
            record = records[row['asset_id']]
            source = record['provenance']['source']
            identity = source.get('production_identity') or record['provenance'].get('production_identity', {})
            expected = 'nuscenes:' + row['scene'] + ':' + row['instance_token']
            if identity.get('status') != 'matched' or identity.get('native_id') != expected:
                raise ValueError('Catalogue identity changed after inventory')
            dest = a.output/'bindings'/hashlib.sha256(row['asset_id'].encode()).hexdigest()[:24]
            path = snapshot(record, a.library, dest, sha)
            results.append(dict(row, asset_path=str(path.absolute()),
                                library_payload=str((a.library/record['source_path']).resolve()),
                                binding_receipt=str((dest/'binding_receipt.json').absolute())))
        except (OSError, ValueError, KeyError) as error:
            failures.append(dict(asset_id=row['asset_id'], reason=str(error)))
    if found != selected:
        raise ValueError('Selection contains IDs absent from the rigid inventory')
    write(a.output/'inventory.json', dict(inventory, assets=results,
          binding_scope='Selected rigid assets; full inventory retained at source', source_inventory=str(a.inventory.resolve())))
    write(a.output/'receipt.json', dict(catalogue_sha256=sha, selected=len(selected), bound=len(results), failures=failures))
    print(json.dumps(dict(selected=len(selected), bound=len(results), failures=failures)), flush=True)


if __name__ == '__main__':
    main()
