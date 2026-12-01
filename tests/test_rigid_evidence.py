import copy
import unittest
from rigid_evidence import source_policy


def reference(index, occlusion='mild'):
    return dict(source_image=str(index), real_view_eligible=True,
                quality_review=dict(accepted=True, source_sha256=str(index),
                    review=dict(occlusion=occlusion, visible_structure='complete',
                                mask_alignment='good', target_is_vehicle=True)))


class EvidenceTests(unittest.TestCase):
    def test_mild_needs_three_reviewed_distinct_exposures_and_explicit_optin(self):
        refs=[reference(i) for i in range(3)]
        self.assertEqual(source_policy(refs)['mode'], 'insufficient')
        self.assertEqual(source_policy(refs[:2],True)['mode'], 'insufficient')
        result=source_policy(refs,True)
        self.assertEqual(result['mode'],'reviewed_mild_holdout')
        self.assertEqual(result['minimum_iou'],.8)
        self.assertEqual(result['references'][0]['quality_review']['review']['occlusion'],'mild')
        self.assertEqual(source_policy([refs[0],refs[1],copy.deepcopy(refs[0])],True)['mode'],'insufficient')

    def test_rejected_or_heavily_occluded_masks_cannot_be_admitted(self):
        for change in ['rejected','moderate','partial','bad_mask']:
            refs=[reference(i) for i in range(3)]
            q=refs[0]['quality_review']
            if change=='rejected':q['accepted']=False
            if change=='moderate':q['review']['occlusion']='moderate'
            if change=='partial':q['review']['visible_structure']='partial'
            if change=='bad_mask':q['review']['mask_alignment']='bad'
            self.assertEqual(source_policy(refs,True)['mode'],'insufficient')

    def test_clear_sources_keep_original_threshold(self):
        refs=[reference(0,'none'),reference(1,'none'),reference(2)]
        result=source_policy(refs,True)
        self.assertEqual(result['mode'],'clear')
        self.assertEqual(len(result['references']),2)
        self.assertEqual(result['minimum_iou'],.75)


    def test_single_clear_requires_optin_and_explicit_good_review(self):
        refs=[reference(0,'none')]
        self.assertEqual(source_policy(refs)['mode'],'insufficient')
        self.assertEqual(source_policy(refs,allow_single_clear=True)['mode'],'single_clear_native_geometry')
        for field,value in [('accepted',False),('accepted',None)]:
            bad=copy.deepcopy(refs);bad[0]['quality_review'][field]=value
            self.assertEqual(source_policy(bad,allow_single_clear=True)['mode'],'insufficient')
        for field,value in [('occlusion','mild'),('mask_alignment','bad'),('visible_structure','partial')]:
            bad=copy.deepcopy(refs);bad[0]['quality_review']['review'][field]=value
            self.assertEqual(source_policy(bad,allow_single_clear=True)['mode'],'insufficient')


    def test_reviewed_legacy_single_source_keeps_review_and_needs_optin(self):
        ref = dict(real_view_eligible=True, source_image='source.jpg',
                   rgba_path='mask.png', sha256='verified-by-binding',
                   quality_review=dict(accepted=True, reason='legacy review'))
        original = copy.deepcopy(ref)
        self.assertEqual(source_policy([ref], allow_single_clear=True)['mode'], 'insufficient')
        self.assertEqual(source_policy([ref], allow_single_reviewed=True)['mode'],
                         'single_reviewed_native_geometry')
        self.assertEqual(ref, original)
        for field in ('rgba_path', 'sha256', 'source_image'):
            bad = copy.deepcopy(ref); bad.pop(field)
            self.assertEqual(source_policy([bad], allow_single_reviewed=True)['mode'], 'insufficient')
        ref['quality_review']['accepted'] = False
        self.assertEqual(source_policy([ref], allow_single_reviewed=True)['mode'], 'insufficient')


if __name__=='__main__':unittest.main()
