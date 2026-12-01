import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tools import source_obstacle_policy as policy


class ExplicitBarrierSubtypeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        def save(name, value):
            path = root/name
            path.write_text(json.dumps(value))
            return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        panel = save('panel.json', {'pixels': 'directly viewed source'})
        index = save('index.json', {'names': {'reviewed': 'R01'}, 'panels': [panel],
            'frames': [{'members': [{'instance_token': 'reviewed', 'category': 'movable_object.barrier'}]}]})
        self.kind = 'portable_slatted_construction_barricade'
        self.review = save('review.json', {'source_review_complete': True, 'source_index': index,
            'viewed_panels': [panel], 'accept': {'R01': [0]},
            'explicit_non_water_barrier_subtypes': {'reviewed': self.kind}})
        exemption = save('exemptions.json', {'records': [{'physical_instance_token': 'legacy'}]})
        config = save('policy.json', {'obstacle_selection_update': {
            'existing_selected_exemption': exemption, 'allowed_other_barrier_subtypes': ['concrete_barrier'],
            'excluded_new_subtypes': ['plastic_water_filled_jersey_barrier']}})
        self.addCleanup(patch.stopall)
        patch.object(policy, 'POLICY', Path(config['path'])).start()
        patch.object(policy, 'canonical_instance', side_effect=lambda t: t).start()

    def check(self, token='reviewed', kind=None, evidence=None):
        return policy.obstacle_source_block(token, 'movable_object.barrier', kind, evidence)

    def test_only_reviewed_instance_and_form_are_admitted(self):
        self.assertIsNone(self.check(kind=self.kind, evidence=self.review))
        self.assertIsNotNone(self.check(kind=self.kind))
        self.assertIsNotNone(self.check(token='another', kind=self.kind, evidence=self.review))
        self.assertIsNotNone(self.check(kind='unknown_barrier', evidence=self.review))

    def test_water_barrier_exclusion_and_existing_exemptions_remain(self):
        self.assertEqual(self.check(kind='plastic_water_filled_jersey_barrier', evidence=self.review)['status'],
                         'excluded_new_plastic_water_barrier')
        self.assertIsNone(self.check(token='legacy', kind='plastic_water_filled_jersey_barrier'))
        self.assertIsNone(self.check(kind='concrete_barrier'))

    def test_changed_review_or_visual_evidence_is_rejected(self):
        p = Path(self.review['path']); original = p.read_text()
        p.write_text(original+' ')
        with self.assertRaisesRegex(ValueError, 'review changed'):
            self.check(kind=self.kind, evidence=self.review)
        p.write_text(original)
        viewed = Path(json.loads(original)['viewed_panels'][0]['path'])
        viewed.write_text('different pixels')
        with self.assertRaisesRegex(ValueError, 'panel changed'):
            self.check(kind=self.kind, evidence=self.review)


if __name__ == '__main__':
    unittest.main()
