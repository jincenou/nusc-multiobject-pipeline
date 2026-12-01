"""Index native support across the fixed raw scope without approving source views."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from tools.source_screening_state import read, write, sha
from tools.real_instance_identity import canonical_instance, identity_aliases


def choose_native(options, preferred, override=None):
    if override is not None:
        matches=[entry for entry in options if entry[0].resolve()==Path(override).resolve()]
        if len(matches)!=1:
            raise ValueError('Explicit native override must match one validated scene proof')
        return matches[0]
    return max(options, key=lambda x:(str(x[0])==preferred, x[0].stat().st_mtime_ns))


def supported_at_capture(native, frame):
    if native is None:return set()
    times=[e['timestamp_us']/1e6-native['time_offset'] for e in frame['exposures']]
    return {m['instance_token'] for m in frame['rigid_candidates']
            if (actor:=native['actors'].get(m['instance_token']))
            and min(times)>=min(actor['timestamps'])-1e-5
            and max(times)<=max(actor['timestamps'])+1e-5}


def choose_capture_superset(primary, alternatives, frame):
    selected=primary; supported=supported_at_capture(primary,frame)
    for candidate in alternatives:
        possible=supported_at_capture(candidate,frame)
        if supported < possible:
            selected=candidate;supported=possible
    return selected


def build(fresh, output, native_overrides=(), native_supersets=()):
    assert not output.exists(), 'Preserve immutable opportunity snapshots'
    root = fresh.parent
    aliases = identity_aliases()
    physical = lambda token: canonical_instance(token, aliases)
    captures_path = fresh/'object_first_candidates_v1/captures.json.gz'
    captures = json.loads(gzip.decompress(captures_path.read_bytes()))['captures']
    scope = read(root/'batch50/scope.json')['scenes']
    assert len(captures) == 10708 and len({r['capture_id'] for r in captures}) == 10708
    evidence = []
    admitted = set()
    for p in [fresh/'inputs_v1/objects.json', fresh/'source_masks_batch02/selected.json',
              fresh/'reused_gt_source_inputs02/selected.json']:
        data = read(p)
        rows = data['objects'] if isinstance(data, dict) else data
        for r in rows:
            admitted.add(physical(r.get('physical_instance_token', r.get('instance_token'))))
        evidence.append(dict(path=str(p), sha256=sha(p)))
    native_candidates = defaultdict(list)
    for p in sorted(root.rglob('native.json')):
        d = read(p)
        if d.get('scene') not in scope:
            continue
        ckpt = Path(d['checkpoint'])
        if not ckpt.is_absolute():ckpt=PROJECT/ckpt
        if (not ckpt.is_file() or not (p.parent/'native.captures.pt').is_file()
                or ckpt.stat().st_mtime_ns > p.stat().st_mtime_ns
                or d.get('actor_position_max_error_m', 1) >= 1e-5
                or d.get('actor_rotation_max_error', 1) >= 1e-5):
            continue
        native_candidates[d['scene']].append((p, d))
    # Prefer proofs already used by production, otherwise the latest valid proof.
    preferred = {r['scene']:r['native']['path'] for r in read(fresh/'native_readiness_v1.json')['captures']}
    overrides={}
    for path in native_overrides:
        path=Path(path).resolve();scene=read(path)['scene']
        if scene in overrides or scene not in scope:
            raise ValueError('Native override must name a distinct scene inside the fixed scope')
        overrides[scene]=path
    if not set(overrides)<=set(native_candidates):
        raise ValueError('No valid native proof for overridden scene')
    def native_record(p,d):
        return dict(path=str(p),sha256=sha(p),captures=str(p.parent/'native.captures.pt'),
                    checkpoint=d['checkpoint'],time_offset=d['time_offset'],
                    actors={a['instance_token']:a for a in d['actors'] if a['gaussians']>0})
    supplementary=defaultdict(list)
    for path in native_supersets:
        path=Path(path).resolve();scene=read(path)['scene']
        if scene not in scope:raise ValueError('Supplementary native proof is outside the fixed scope')
        p,d=choose_native(native_candidates[scene],None,path)
        supplementary[scene].append(native_record(p,d))
    native = {}
    for scene, options in native_candidates.items():
        p, d = choose_native(options,preferred.get(scene),overrides.get(scene))
        native[scene] = native_record(p,d)
    records = []
    support = defaultdict(list)
    cooccurrence = Counter()
    enriched=[]
    for frame in captures:
        primary=native.get(frame['scene'])
        n = choose_capture_superset(primary,supplementary[frame['scene']],frame)
        if n is not primary:
            enriched.append(dict(capture_id=frame['capture_id'],previous_native=primary['path'] if primary else None,
                                 selected_native=n['path'],added_instances=sorted(supported_at_capture(n,frame)-supported_at_capture(primary,frame))))
        members = [r['instance_token'] for r in frame['rigid_candidates']]
        missing, interval, usable = [], [], []
        for token in members:
            actor = n['actors'].get(token) if n else None
            if not actor:
                missing.append(token)
            else:
                times = [e['timestamp_us']/1e6-n['time_offset'] for e in frame['exposures']]
                if min(times) < min(actor['timestamps'])-1e-5 or max(times) > max(actor['timestamps'])+1e-5:
                    interval.append(token)
                else:
                    usable.append(token)
                    support[physical(token)].append(frame['capture_id'])
        admitted_usable = [t for t in usable if physical(t) in admitted]
        if len(admitted_usable) >= 2:
            cooccurrence.update(physical(t) for t in admitted_usable)
        records.append(dict(capture_id=frame['capture_id'], scene=frame['scene'],
                            members=members, native_missing=missing, native_interval_unsupported=interval,
                            native_supported=usable, source_admitted_native_supported=admitted_usable,
                            captures=n['captures'] if n else None,
                            native=dict(path=n['path'],sha256=n['sha256']) if n else None,
                            prior_publication=None, capture_quality_approved=False))
    output.mkdir(parents=True)
    for name, value in [('captures',dict(captures=captures)), ('native_readiness',dict(captures=records))]:
        # Plain JSON also supports the existing CPU binding planner.
        write(output/(name+'.json'), value)
    pending = read(fresh/'generation_inputs_v3/asset_routes.json')['assets']
    priorities = [dict(instance_token=a['source']['instance_token'], physical_instance_token=physical(a['source']['instance_token']),
                       scene=a['scene_id'], category=a['category'],
                       native_supported_captures=len(support[physical(a['source']['instance_token'])]),
                       source_admitted_multiobject_opportunities=cooccurrence[physical(a['source']['instance_token'])])
                  for a in pending]
    priorities.sort(key=lambda r:(-r['source_admitted_multiobject_opportunities'], -r['native_supported_captures'],r['instance_token']))
    write(output/'generation_priority.json', dict(objects=priorities, purpose='Scheduling only; no new source or capture quality approval'))
    summary = dict(scenes=len(scope), captures=len(records), native_proofs=len(native),
                   missing_native_scenes=sorted(set(scope)-set(native)), admitted_physical_objects=len(admitted),
                   raw_physical_objects_with_native_support=sum(bool(v) for v in support.values()),
                   captures_with_two_native_supported=sum(len(r['native_supported']) >= 2 for r in records),
                   captures_with_two_source_admitted_native_supported=sum(len(r['source_admitted_native_supported']) >= 2 for r in records),
                   pending_generation_inputs=len(priorities),
                   pending_inputs_with_native_support=sum(r['native_supported_captures'] > 0 for r in priorities),
                   pending_inputs_without_native_support=sum(r['native_supported_captures'] == 0 for r in priorities),
                   source_inputs=evidence, raw_captures=dict(path=str(captures_path),sha256=sha(captures_path)),
                   explicit_native_overrides={scene:dict(path=str(p),sha256=sha(p)) for scene,p in overrides.items()},
                   capture_superset_selections=enriched,
                   distinct_selected_native_proofs=len({r['native']['path'] for r in records if r['native']}),
                   capture_quality_approved=False, legacy_asset_lookup=False,
                   note='Native support and source identity only; individual target exposure quality and full usable membership remain required.')
    write(output/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fresh', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--native-override',type=Path,action='append',default=[],
                   help='Use this existing validated proof for its scene; preserve all prior snapshots')
    p.add_argument('--native-superset',type=Path,action='append',default=[],
                   help='Use an existing proof only where it adds support without losing any member at all six exposure times')
    a = p.parse_args()
    build(a.fresh.resolve(), a.output.resolve(),a.native_override,a.native_superset)
