import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('publish_reviewed',Path(__file__).resolve().parents[1]/'tools/publish_reviewed.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class PublicationReviewTests(unittest.TestCase):
    def test_changed_or_low_overlap_view_cannot_be_published_without_review(self):
        view={'files':{s:{'sha256':s} for s in ['input','target','removed']}}
        with self.assertRaisesRegex(ValueError,'no passed visual review'):module.decide_view(view,None,'audit')
        decision=dict(decision='visual_checks_passed',audit_sha256='audit',source_silhouette_iou=.7,
            checks={k:'reviewed' for k in ['original_person_removal','identity_accessories','external_occlusion','action','floating_fragments']})
        self.assertEqual(module.decide_view(view,decision,'audit'),'visual_checks_passed')
        with self.assertRaisesRegex(ValueError,'different render audit'):module.decide_view(view,decision,'changed-audit')
        decision['source_silhouette_iou']=.648
        with self.assertRaisesRegex(ValueError,'below policy threshold'):module.decide_view(view,decision,'audit')

    def test_no_edit_requires_removed_scene_to_match_too(self):
        view={'files':{s:{'sha256':'same'} for s in ['input','target','removed']}}
        self.assertEqual(module.decide_view(view,None,'audit'),'verified_no_edit')
        view['files']['removed']['sha256']='different'
        with self.assertRaisesRegex(ValueError,'no passed visual review'):module.decide_view(view,None,'audit')


if __name__=='__main__':unittest.main()
