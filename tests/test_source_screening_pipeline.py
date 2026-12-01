import asyncio
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from PIL import Image
from tools import source_screening_state as state
from tools import qwen_source_screening as qwen
from tools.build_screened_asset_batch import disposition
from tools.freeze_reviewed_supplement import generation_category, generation_prompts


def frame(index, members=None):
    return dict(scene='scene-test', timestamp_us=1_000_000+index*100_000,
                exposures=[dict(camera=c, sample_data_token=f'{c}-{index}',timestamp_us=1_000_000+index*100_000+j*1000)
                           for j,c in enumerate(sorted(state.CAMERAS))],
                members=list(members) if members is not None else ['a'*32,'b'*32,'c'*32],
                eligible_instances=list(members) if members is not None else ['a'*32,'b'*32,'c'*32])


def clip(count=1, name='clip', start=0):
    frames=[frame(i) for i in range(start,start+count)]
    return dict(clip_id=name,captures=frames,center_capture_id=state.capture_identity(frames[(count-1)//2]),
                sampling_validation=dict(status='validated',evidence='bounded motion/exposure experiment',maximum_gap_us=150000))


class BudgetTest(unittest.TestCase):
    def human_clip(self, directory, count=1, name='human', start=0):
        p = clip(count, name, start)
        for f in p['captures']:
            f.update(members=['a'*32], eligible_instances=['a'*32])
        receipt = Path(directory)/(name+'.json')
        state.write(receipt, dict(scene='scene-test', instance_token='a'*32,
            category='human.pedestrian.adult', identity_mask_pose_final_approval=True,
            approved_capture_ids=[state.capture_identity(f) for f in p['captures']]))
        for f in p['captures']:
            f['human_input_reviews'] = {'a'*32: dict(path=str(receipt), sha256=state.sha(receipt))}
        return p, receipt

    def test_one_qualified_human_suffices_but_all_members_still_required(self):
        with tempfile.TemporaryDirectory() as d:
            p, _ = self.human_clip(d)
            self.assertEqual(state.validate_plan([p])['counts'], {'a'*32: 1})
            p['captures'][0]['eligible_instances'].append('b'*32)
            with self.assertRaisesRegex(ValueError, 'all eligible'):
                state.validate_plan([p])
            p['captures'][0]['members'].append('b'*32)
            self.assertEqual(len(state.validate_plan([p])['counts']), 2)

    def test_source_only_wrong_identity_or_stale_human_review_cannot_qualify(self):
        with tempfile.TemporaryDirectory() as d:
            for change in [dict(identity_mask_pose_final_approval=False),
                           dict(instance_token='b'*32), dict(category='vehicle.car'),
                           dict(approved_capture_ids=[]), dict(scene='another-scene')]:
                p, path = self.human_clip(d)
                row = state.read(path); row.update(change); state.write(path, row)
                p['captures'][0]['human_input_reviews']['a'*32]['sha256'] = state.sha(path)
                with self.assertRaisesRegex(ValueError, 'completed input review'):
                    state.validate_plan([p])
            p, path = self.human_clip(d)
            path.write_text(path.read_text()+'\n')
            with self.assertRaisesRegex(ValueError, 'completed input review'):
                state.validate_plan([p])
            p['captures'][0].pop('human_input_reviews')
            p['captures'][0]['human'] = True
            with self.assertRaisesRegex(ValueError, 'at least three'):
                state.validate_plan([p])

    def test_single_human_keeps_global_ten_time_and_single_process_limits(self):
        with tempfile.TemporaryDirectory() as d:
            p, _ = self.human_clip(d, 10)
            self.assertEqual(state.validate_plan([p])['counts']['a'*32], 10)
            q, _ = self.human_clip(d, 1, 'next', 11)
            with self.assertRaisesRegex(ValueError, 'overlaps clips'):
                state.validate_plan([p, q])
            too_long, _ = self.human_clip(d, 11, 'too-long')
            with self.assertRaisesRegex(ValueError, '1..10 real captures'):
                state.validate_plan([too_long])

    def test_three_member_reference_suffices_and_six_is_not_a_cap(self):
        self.assertEqual(len(state.validate_plan([clip()])['counts']),3)
        p=clip();p['captures']=[frame(0,['a'*32,'b'*32])]
        with self.assertRaisesRegex(ValueError,'at least three'):state.validate_plan([p])
        p['captures']=[frame(0,[letter*32 for letter in 'abcdef0'])]
        self.assertEqual(len(state.validate_plan([p])['counts']),7)

    def test_cross_camera_and_asset_versions_do_not_expand_budget(self):
        p=clip(10)
        self.assertEqual(state.validate_plan([p])['counts']['a'*32],10)
        p['captures'][0]['asset_version']='new-version'
        with self.assertRaises(ValueError):state.validate_plan([p,clip(1,'new-asset-version',11)])
        with self.assertRaises(ValueError):state.validate_plan([clip(11)])

    def test_one_combination_and_all_members(self):
        with self.assertRaises(ValueError):state.validate_plan([clip(),clip(name='other-subset')])
        p=clip();p['captures'][0]['eligible_instances']+=['d'*32]
        with self.assertRaises(ValueError):state.validate_plan([p])

    def test_natural_member_changes_allowed(self):
        p=clip(5)
        p['captures'][0]['members']=['a'*32]
        p['captures'][0]['eligible_instances']=['a'*32]
        p['captures'][4]['members']=['b'*32,'d'*32]
        p['captures'][4]['eligible_instances']=['b'*32,'d'*32]
        self.assertEqual(state.validate_plan([p])['counts']['d'*32],1)

    def test_unvalidated_sampling_and_spliced_times_rejected(self):
        p=clip(3);p['sampling_validation']['status']='six_hz_candidate'
        with self.assertRaises(ValueError):state.validate_plan([p])
        p=clip(3);p['captures'][-1]['timestamp_us']+=10_000_000
        with self.assertRaises(ValueError):state.validate_plan([p])

    def test_resume_is_idempotent_and_membership_changes_are_not_metadata_edits(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ledger.json';p=clip()
            state.commit_clips(path,[p]);state.commit_clips(path,[p])
            self.assertEqual(len(state.read(path)['clips']),1)
            changed=copy.deepcopy(p)
            changed['captures'][0]['members']+=['d'*32]
            with self.assertRaises(ValueError):state.commit_clips(path,[changed])
            self.assertEqual(state.read(path)['counts']['a'*32],1)


class EvidenceTest(unittest.TestCase):
    def test_unpublished_generation_is_resumed_not_duplicated_in_another_batch(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/'first';b=root/'second';registry=root/'registry'
            route=dict(obj_id='one',source={'instance_token':'a'*32})
            self.assertEqual(len(state.partition_generation_registry([route],registry,a)[0]),1)
            state.write(registry/('a'*32+'.json'),dict(batch=str(a),generation_receipt=str(a/'generation.json'),state='needs_resume'))
            novel,pending=state.partition_generation_registry([route],registry,b)
            self.assertFalse(novel);self.assertEqual(pending[0]['original_batch'],str(a))
            self.assertEqual(len(state.partition_generation_registry([route],registry,a)[0]),1)

    def test_mask_and_crop_mapping_changes_invalidate_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);source=d/'source.png';mask=d/'mask.png';rgba=d/'rgba.png';anchor=d/'white.jpg'
            Image.new('RGB',(1600,900),'gray').save(source)
            Image.new('L',(1600,900),255).save(mask)
            Image.new('RGBA',(200,200),(100,100,100,255)).save(rgba)
            Image.new('RGB',(200,200),'gray').save(anchor)
            v=dict(source=str(source),source_sha256=state.sha(source),mask_path=str(mask),mask_sha256=state.sha(mask),
                   rgba_path=str(rgba),sha256=state.sha(rgba),anchor=str(anchor),crop_box=[0,0,200,200])
            self.assertTrue(state.valid_segment(v))
            v['crop_box']=[0,0,199,200]
            self.assertFalse(state.valid_segment(v))

    def test_segmentation_identity_ignores_clip_and_vlm_but_not_source_box(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'source';p.write_bytes(b'image')
            row=dict(scene='s',instance_token='a'*32,clip_id='one')
            view=dict(source=str(p),sample_data_token='exposure',bbox_xyxy=[0,0,200,200])
            key=state.segmentation_key(row,view,'sam-model')
            row.update(clip_id='two',vlm_prompt='new');self.assertEqual(key,state.segmentation_key(row,view,'sam-model'))
            view['bbox_xyxy'][0]=1;self.assertNotEqual(key,state.segmentation_key(row,view,'sam-model'))

    def test_existing_uncertain_or_missing_assets_do_not_become_new_generation(self):
        self.assertEqual(disposition([dict(action='hold_existing_for_review')],True),'complete_preprocessing_or_existing_asset_review')
        self.assertEqual(disposition([],False),'dedup_incomplete_hold')
        self.assertEqual(disposition([],True),'needs_generation')
        self.assertNotEqual(disposition([dict(action='reuse_existing',excluded_version=True)],True),'reuse_existing')

    def test_nonvehicles_and_humans_do_not_use_vehicle_prompts(self):
        prompts,vehicle=generation_prompts(generation_category('movable_object.barrier'),'concrete road barrier')
        self.assertFalse(vehicle)
        self.assertNotIn('exact vehicle',prompts[0])
        with self.assertRaises(ValueError):generation_prompts('human.pedestrian.adult','person')


class PhysicalIdentityTest(unittest.TestCase):
    def test_annotation_aliases_do_not_reset_time_budget(self):
        aliases={'d'*32:'a'*32}
        first=clip(10)
        second=clip(1,'next-scene',11)
        second['captures'][0].update(members=['d'*32,'e'*32,'f'*32],
                                     eligible_instances=['d'*32,'e'*32,'f'*32])
        with patch.object(state,'identity_aliases',return_value=aliases):
            with self.assertRaisesRegex(ValueError,'overlaps clips'):
                state.validate_plan([first,second])
            self.assertEqual(state.validate_plan([second])['counts']['a'*32],1)

    def test_two_annotation_aliases_are_not_two_center_objects(self):
        p=clip();p['captures']=[frame(0,['a'*32,'d'*32,'b'*32])]
        with patch.object(state,'identity_aliases',return_value={'d'*32:'a'*32}):
            with self.assertRaisesRegex(ValueError,'at least three'):state.validate_plan([p])
            p['captures']=[frame(0,['a'*32,'d'*32,'b'*32,'c'*32])]
            with self.assertRaisesRegex(ValueError,'annotation aliases'):state.validate_plan([p])

    def test_generation_checks_original_alias_receipts_and_same_batch_duplicates(self):
        with tempfile.TemporaryDirectory() as d, patch.object(state,'identity_aliases',return_value={'d'*32:'a'*32}):
            root=Path(d);registry=root/'registry';batch=root/'new'
            primary=dict(obj_id='one',source={'instance_token':'a'*32})
            alias=dict(obj_id='two',source={'instance_token':'d'*32})
            novel,pending=state.partition_generation_registry([primary,alias],registry,batch)
            self.assertEqual([r['obj_id'] for r in novel],['one'])
            self.assertEqual(pending[0]['primary_obj_id'],'one')
            state.write(registry/('d'*32+'.json'),dict(batch=str(root/'old'),obj_id='old-alias',
                generation_receipt=str(root/'old/generation.json'),state='generated_pending_curation'))
            novel,pending=state.partition_generation_registry([primary],registry,batch)
            self.assertFalse(novel)
            self.assertEqual(pending[0]['physical_instance_token'],'a'*32)
            self.assertEqual(pending[0]['original_batch'],str(root/'old'))

    def test_native_annotation_tokens_remain_in_committed_frames(self):
        with tempfile.TemporaryDirectory() as d, patch.object(state,'identity_aliases',return_value={'d'*32:'a'*32}):
            p=clip();p['captures']=[frame(0,['d'*32,'b'*32,'c'*32])]
            result=state.commit_clips(Path(d)/'ledger.json',[p])
            self.assertEqual(result['counts']['a'*32],1)
            self.assertEqual(result['clips'][0]['captures'][0]['members'][0],'d'*32)


class ReviewTest(unittest.TestCase):
    def make_job(self,d):
        p=Path(d)/'source.png';Image.new('RGB',(1600,900),'gray').save(p)
        return dict(job_id='one',stage='raw_source',scene='scene-test',instance_token='a'*32,category='vehicle.car',
                    identity_verified=True,source_sha256=state.sha(p),images=[str(p)],metadata={},
                    view=dict(source=str(p),sample_token='s',sample_data_token='sd',bbox_xyxy=[0,0,400,300]))

    def test_user_acceptance_bound_to_exact_source_and_never_mask(self):
        with tempfile.TemporaryDirectory() as d:
            job=self.make_job(d)
            decision=dict(decision='accept_source_candidate',author='user',scene=job['scene'],
                          instance_token=job['instance_token'],source_sample_data_tokens=['sd'],source_sha256=job['source_sha256'])
            with patch.object(qwen,'feedback',return_value={'decisions':[decision]}),patch.object(qwen,'reviewed_rejection',return_value=None):
                self.assertEqual(qwen.exact_source_override(job)['decision'],'accept')
                job['view']['sample_data_token']='different_time';self.assertIsNone(qwen.exact_source_override(job))
                job['stage']='mask';self.assertIsNone(qwen.exact_source_override(job))

    def test_humans_are_not_exempt_from_actual_intake(self):
        with tempfile.TemporaryDirectory() as d:
            job=self.make_job(d);job['category']='human.pedestrian.adult'
            self.assertEqual(qwen.hard_decision(job)['decision'],'review')

    def test_cached_model_accept_is_rechecked_by_current_admission_policy(self):
        class Fake:
            calls=0
            def __init__(self,**kw):self.models=NS(list=self.models_list);self.chat=NS(completions=NS(create=self.create))
            async def models_list(self):return NS(data=[NS(id='model')])
            async def create(self,**kw):
                Fake.calls+=1
                value={k:'yes' for k in qwen.FIELDS['raw_source']};value['evidence']='Clearly observed body.'
                return NS(choices=[NS(finish_reason='stop',message=NS(content=json.dumps(value)))])
            async def close(self):pass
        with tempfile.TemporaryDirectory() as d,patch('openai.AsyncOpenAI',Fake),patch.object(qwen,'exact_source_override',return_value=None):
            job=self.make_job(d);out=Path(d)/'review'
            a=asyncio.run(qwen.run_jobs([job],out,['http://unused'],'model','revision'))
            b=asyncio.run(qwen.run_jobs([job],out,['http://unused'],'model','revision'))
            self.assertEqual(Fake.calls,1);self.assertEqual(b['cache_hits'],1)
            self.assertEqual(a['results'][0]['model_only_decision'],'accept')
            self.assertEqual(b['results'][0]['decision'],'review')
            reused=asyncio.run(qwen.run_jobs([job],Path(d)/'another-batch',['http://unused'],'model','revision',cache_root=out/'cache'))
            self.assertEqual(reused['requests'],0);self.assertEqual(Fake.calls,1)
            asyncio.run(qwen.run_jobs([job],out,['http://unused'],'model','new-revision'))
            self.assertEqual(Fake.calls,2)
            with patch.dict(qwen.PROMPTS,raw_source=qwen.PROMPTS['raw_source']+' Changed criterion.'):
                asyncio.run(qwen.run_jobs([job],out,['http://unused'],'model','new-revision'))
            self.assertEqual(Fake.calls,3)

    def test_truncated_response_is_held_and_not_cached(self):
        class Fake:
            def __init__(self,**kw):self.models=NS(list=self.models_list);self.chat=NS(completions=NS(create=self.create))
            async def models_list(self):return NS(data=[NS(id='model')])
            async def create(self,**kw):return NS(choices=[NS(finish_reason='length',message=NS(content='{}'))])
            async def close(self):pass
        with tempfile.TemporaryDirectory() as d,patch('openai.AsyncOpenAI',Fake),patch.object(qwen,'exact_source_override',return_value=None):
            out=Path(d)/'review';job=self.make_job(d)
            report=asyncio.run(qwen.run_jobs([job],out,['http://unused'],'model','revision'))
            self.assertEqual(report['results'][0]['decision'],'review')
            self.assertEqual(report['results'][0]['reasons'],['review_error'])
            self.assertFalse(list((out/'cache').glob('**/*.json')))

    def test_missing_source_is_a_hold_instead_of_a_batch_crash(self):
        class Fake:
            def __init__(self,**kw):self.models=NS(list=self.models_list)
            async def models_list(self):return NS(data=[NS(id='model')])
            async def close(self):pass
        with tempfile.TemporaryDirectory() as d,patch('openai.AsyncOpenAI',Fake):
            job=self.make_job(d);Path(job['images'][0]).unlink()
            report=asyncio.run(qwen.run_jobs([job],Path(d)/'review',['http://unused'],'model','revision'))
            self.assertEqual(report['results'][0]['decision'],'review')
            self.assertEqual(report['requests'],0)

    def test_negative_or_uncertain_field_cannot_claim_accept(self):
        fields={k:'yes' for k in qwen.FIELDS['mask']};fields['evidence']='Boundary mismatch.'
        fields['observed_structure_retained']='no'
        self.assertEqual(qwen.visual_decision('mask',fields)[0],'reject')
        fields['observed_structure_retained']='uncertain'
        self.assertEqual(qwen.visual_decision('mask',fields)[0],'review')


if __name__=='__main__':unittest.main()
