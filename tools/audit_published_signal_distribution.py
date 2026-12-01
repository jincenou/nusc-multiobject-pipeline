"""Read-only audit of published object-times, with separate unique-instance counts."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from insertion_signal_policy import assess


def run(dataset, raw):
    categories = {x['token']: x['name'] for x in json.loads((raw / 'category.json').read_text())}
    category = {x['token']: categories[x['category_token']] for x in json.loads((raw / 'instance.json').read_text())}
    counts = collections.Counter()
    pixels = collections.defaultdict(collections.Counter)
    fractions = collections.defaultdict(collections.Counter)
    instances = collections.defaultdict(set)
    scenes = collections.defaultdict(set)
    failures = []
    heavy_occlusion_candidates = []
    groups = 0
    human_below_rigid_gate = 0
    source = dataset / 'metadata/groups.jsonl'
    for line in source.open():
        g = json.loads(line)
        a = json.loads((dataset / g['object_visibility_evidence']).read_text())
        kinds = {t: m['kind'] for t, m in g['members'].items()}
        result = assess(a['views'], kinds)
        groups += 1
        if result['disposition'] != 'keep':
            failures.append(dict(group_id=g['group_id'], result=result))
        for token, kind in kinds.items():
            cat = category.get(token, 'unknown_official_category')
            key = kind + ':' + cat
            obs = [o for v in a['views'] for o in v.get('object_visibility', []) if o['instance_token'] == token]
            # Select one actual view; do not combine area and visibility from different cameras.
            best = max(obs, key=lambda o: o['visible_pixels'], default={})
            area = best.get('visible_pixels', 0)
            area_bin = next((label for bound, label in [(1000, '<1000'), (3000, '1000-2999'), (10000, '3000-9999'), (50000, '10000-49999')] if area < bound), '>=50000')
            fraction = best.get('visible_fraction')
            fraction_bin = 'undefined' if fraction is None else '<0.1' if fraction < .1 else '0.1-0.5' if fraction < .5 else '>=0.5'
            if kind == 'rigid' and fraction is not None and fraction < .1:
                heavy_occlusion_candidates.append(dict(group_id=g['group_id'], scene=g['scene'], instance_token=token,
                    camera=best.get('camera'), visible_pixels=area, visible_fraction=fraction,
                    audit=g['object_visibility_evidence'], disposition='inspect_final_input_not_automatic_rejection'))
            counts[key] += 1
            pixels[key][area_bin] += 1
            fractions[key][fraction_bin] += 1
            instances[key].add((g['scene'], token))
            scenes[key].add(g['scene'])
            if kind == 'human' and not result['members'][token]['qualifying_cameras']:
                human_below_rigid_gate += 1
    return dict(dataset=str(dataset), groups=groups, groups_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                object_times=dict(counts), unique_instances={k: len(v) for k, v in instances.items()},
                unique_scenes={k: len(v) for k, v in scenes.items()},
                best_camera_visible_pixels={k: dict(v) for k, v in pixels.items()},
                best_camera_visible_fraction={k: dict(v) for k, v in fractions.items()},
                human_object_times_below_rigid_gate_retained=human_below_rigid_gate,
                signal_policy_violations=failures,
                heavy_occlusion_candidates=heavy_occlusion_candidates,
                scope='All published group-instance combinations. Repeated combinations count as object-times, not unique assets. Fractions are clipped in-frame rendered visibility, not full amodal coverage. No distance estimate or new rejection threshold introduced.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.dataset.resolve(), args.raw)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(groups=result['groups'], violations=len(result['signal_policy_violations']), human_exempt_object_times=result['human_object_times_below_rigid_gate_retained'])))
