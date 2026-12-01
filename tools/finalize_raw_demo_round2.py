"""Freeze ten visually reviewed raw demo captures, with stable instance labels."""
from collections import Counter
import hashlib
import html
from pathlib import Path
import time

from PIL import Image

from tools.build_raw_multiobject_demo import RUN, ROOT, read, write, load_scene, draw_demo
from tools.raw_source_candidate_policy import size_rejection, reviewed_rejection

M = RUN/'consolidated_preparation_20261128/multiobject_rebuild_v1'
O = M/'demo_round2'


def main():
    # Every proposal member was inspected. These are source-image decisions,
    # not generation, segmentation or insertion quality approvals.
    reviews = {
        'scene-0002': ('full_source_center', ['O01','O02','O05','O07','O08','O10'], {
            'O03':'Construction vehicle mostly hidden by the passing taxi; source cannot constrain its full shape.',
            'O04':'Barrier native source is soft; enlarged crop conceals the limited source detail.',
            'O06':'Barrier source blur leaves weak edges and structure.',
            'O09':'Excavator arm and lower body are obscured or outside the crop; insufficient complete source structure.'}),
        'scene-0073': ('center_00', ['O01','O03'], {
            'O02':'Trailer is not a sufficiently independent complete source; substantial overlap with tractor.',
            'O04':'Rear truck overlaps the closer truck, hiding substantial chassis and cargo shape.',
            'O05':'Foliage hides most of the truck.', 'O06':'Foliage hides trailer structure.',
            'O07':'Hedge hides most of the truck; distant visible cab alone is insufficient.'}),
        'scene-0103': ('full_source_center', ['O01','O02','O06','O08','O10'], {
            'O03':'Dark and soft source does not clearly resolve roof equipment and body structure.',
            'O04':'Small soft source with overlapping structure; weak construction reference.',
            'O05':'Parked vehicle is small and partly hidden by adjacent cars.',
            'O07':'Foreground car hides most of the service truck chassis and cab.',
            'O09':'Small minivan source partly hidden by a nearer vehicle.'}),
        'scene-0246': ('center_00', ['O01','O02','O03','O06','O07','O08','O09','O14'], {
            'O04':'Soft source and neighboring vehicle obscure front-body detail.',
            'O05':'Cadillac source is only 154x102 projected pixels and visibly blurred.',
            'O10':'Dark SUV has visibly blurred edges and poor native source detail.',
            'O11':'Small van source only 124x129 pixels with weak body information.',
            'O12':'Only a cluttered partial trailer/loading structure is visible; whole appearance is underconstrained.',
            'O13':'Cone base is outside the image; the available view does not preserve its complete silhouette.'}),
        'scene-0345': ('full_source_center', ['O01','O02','O06','O07','O09','O10','O11'], {
            'O03':'Barrier is partly covered by a large bag and a nearer barrier.',
            'O04':'Excavator arm and body cannot be recovered reliably from this obstructed source.',
            'O05':'Small van is heavily hidden behind barriers.',
            'O08':'Distant bus is blurred and crossed by a large pole.'}),
        'scene-0465': ('center_00', ['O02','O03','O04','O07','O09'], {
            'O01':'Delivery van is substantially hidden by the near taxi; rain further reduces visible structure.',
            'O05':'Distant small truck source is soft and overlapped by another car.',
            'O06':'Only the rear part of the pickup is in frame.',
            'O08':'Raindrop/smear obscures most of the car body.',
            'O10':'Small distant car partly hidden by the nearer sedan.'}),
        'scene-0718': ('center_00', ['O02','O04'], {
            'O01':'Distant soft van source has lower body occluded by the wall and foliage at the rear.',
            'O03':'Cone effective foreground is narrow and its base is partly hidden by the car.',
            'O05':'Near large vehicle hides much of the bus body and length.'}),
    }
    order = ['scene-1081','scene-0816','scene-0238','scene-0002','scene-0073',
             'scene-0103','scene-0246','scene-0345','scene-0465','scene-0718']
    inventory = read(RUN/'inventory_reuse_v2/inventory_222.json')
    scope = {r['scene'] for r in inventory['scenes']}
    scope.update(p.parent.name for p in (RUN/'extensions/complex_environment30_20261125/scenes').glob('scene-*/prepared.json'))
    excluded = set(read(RUN/'consolidated_preparation_20261128/execution_contract.json')['excluded_scenes'])
    summaries, identities, verification = [], set(), []
    for number, name in enumerate(order, 1):
        assert name in scope and name not in excluded
        scene = load_scene(name)
        if name in reviews:
            source_dir, keep, decisions = reviews[name]
            source = O/'proposals'/name/source_dir/'candidate.json'
            row = read(source)
            assert set(keep) | set(decisions) == {m['demo_id'] for m in row['members']}
            rejects = {m['instance_token']: decisions[m['demo_id']] for m in row['members'] if m['demo_id'] in decisions}
        else:
            source = M/'demos'/name/'reviewed_v2/candidate.json'
            row, rejects = read(source), {}
        out = O/'reviewed'/name
        result = draw_demo(scene, row, out, rejects)
        if name in reviews:
            result['excluded_after_source_review'] = row.get('excluded_after_source_review', []) + result['excluded_after_source_review']
        result['review_input'] = str(source)
        result['review_status'] = 'raw_candidate_visual_review_only'
        result['ready_for_asset_generation'] = False
        result['ready_for_joint_insertion'] = False
        result['sampling_default_hz'] = None
        result['planned_retained_times_us'] = [row['timestamp_us']]
        result['demo_is_single_time_example'] = True
        for member in result['members']:
            assert not member['category'].startswith('human.')
            assert not size_rejection(member['category'], member['selected_view']['bbox_xyxy'])
            assert not reviewed_rejection(name, member['instance_token'], row['sample_token'], member['selected_view']['sample_data_token'])
            identity = name, member['instance_token']
            assert identity not in identities
            identities.add(identity)
            v = member['selected_view']
            ann = scene['idx']['sample_annotation'][v['annotation_token']]
            assert ann['instance_token'] == member['instance_token'] and ann['sample_token'] == row['sample_token']
            for view in member['source_views']:
                sd = scene['idx']['sample_data'][view['sample_data_token']]
                assert sd['timestamp'] == view['timestamp_us']
                image_path = Path('/mnt/public_data/nuScenes')/sd['filename']
                assert image_path == Path(view['source'])
                assert Image.open(image_path).size == (1600,900)
                view['source_sha256'] = hashlib.sha256(image_path.read_bytes()).hexdigest()
            member.update(source_review_status='accepted_for_segmentation_pilot',
                          source_review_note='Raw crop and source appearance reviewed at native pixel scale; mask, native ownership, asset and insertion acceptance remain pending.',
                          generation_ready=False, insertion_ready=False,
                          source_sha256=hashlib.sha256(Path(v['source']).read_bytes()).hexdigest())
        write(out/'candidate.json', result)
        write(out/'source_review.json', dict(source=str(source), retained_ids=[m['demo_id'] for m in result['members']],
              exclusions=result['excluded_after_source_review'], scope='source_candidates_only'))
        top = Image.open(out/'six_cameras.jpg').crop((0,0,1920,930))
        bottom = Image.open(out/'object_crops.jpg')
        combined = Image.new('RGB', (1920,930+bottom.height), '#121923')
        combined.paste(top,(0,0));combined.paste(bottom,((1920-bottom.width)//2,930))
        combined.save(out/'demo.jpg',quality=94)
        summary = dict(number=number,scene=name,source_candidate_instances=len(result['members']),
              categories=dict(Counter(m['category'] for m in result['members'])),
              stable_demo_ids=[m['demo_id'] for m in result['members']],
              sample_token=row['sample_token'],timestamp_us=row['timestamp_us'],
              candidate_json=str(out/'candidate.json'),demo=str(out/'demo.jpg'),
              six_cameras=str(out/'six_cameras.jpg'),object_crops=str(out/'object_crops.jpg'))
        summaries.append(summary)
        verification.append(dict(scene=name,exact_identity_and_raw_exposure_verified=True,
              in_original_222_plus_30_scope=True,scene_exclusion_checked=True,
              source_sizes_meet_initial_floor=True,unique_instances=len(result['members']),
              retained_demo_times_per_instance=1,mask_and_asset_validation_complete=False))
        print(name,len(result['members']),summary['categories'],flush=True)
    write(O/'summary.json',dict(scenes=10,source_candidate_instances=len(identities),
          scope='Ten raw example captures, not the final production selection or a full 252-scene scan.',
          human_note='Humans not counted as passed: scene-0238 has four metadata-supported candidates awaiting actual-input and motion checks; two lack support for this capture.',
          demos=summaries))
    write(O/'verification.json',verification)
    cards=[]
    for r in summaries:
        name=r['scene'];ids=', '.join(r['stable_demo_ids'])
        cards.append(f'<article id="{name}"><h2>{r["number"]}. {name} — {r["source_candidate_instances"]} source candidates</h2><p>{html.escape(ids)}</p><a href="reviewed/{name}/demo.jpg"><img loading="lazy" src="reviewed/{name}/demo.jpg"></a><p><a href="reviewed/{name}/candidate.json">Identity / exposures / source measurements</a></p></article>')
    (O/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>nuScenes raw demo review</title><style>body{background:#111923;color:#eef4fa;font:18px sans-serif;max-width:1600px;margin:auto;padding:24px}img{width:100%}a{color:#79dacc}article{margin:32px 0}nav{line-height:2}</style><h1>10 raw nuScenes demo captures</h1><p>Source candidates only. No generated or inserted imagery. Human intake is reviewed separately. Original IDs are stable; crop enlargement does not change native source quality.</p><nav>'+ ' / '.join(f'<a href="#{r["scene"]}">{r["scene"]}</a>' for r in summaries)+'</nav>'+''.join(cards))
    progress_path = RUN/'consolidated_preparation_20261128/current_progress.json'
    progress = read(progress_path)
    progress.update(updated=time.time(),stage='ten_raw_demos_prepared_after_feedback',raw_demo_scenes=10,
                    raw_demo_unique_instances=len(identities),demo_summary=str(O/'summary.json'),
                    demo_verification=str(O/'verification.json'),segmented_demo_instances=20,
                    segmentation_batch=str(M/'demo_input_batch_v1'),asset_input_package_complete=False,
                    candidate_scope='Ten visually reviewed example captures in original 222 plus 30 scope; full scope selection remains pending.')
    write(progress_path, progress)


if __name__ == '__main__':
    main()
