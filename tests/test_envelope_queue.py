"""A successful process exit alone must never advance incomplete evidence."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from envelope_queue import validate_stage


class QueueEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.root = Path(self.temp.name)
        self.write('status.json', dict(state='finished_pending_visual_review', completed_groups=3, groups=3))
        self.write('contracts.json', dict(contract_passed_groups=3, failures=[], conflicting_duplicate_exposures=[]))
        self.write('geometry_all_records.json', dict(checked_group_views=3, unavailable=[], flagged_exposures=1))
        self.write('review/index.json', dict(pages=[{}],local_envelope_crops=True))

    def tearDown(self):self.temp.cleanup()

    def write(self, name, value):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

    def test_partial_render_cannot_advance_on_exit_zero(self):
        self.write('status.json',dict(state='running',completed_groups=2,groups=3))
        with self.assertRaisesRegex(ValueError,'full source interval'):validate_stage('render',self.root)

    def test_partial_contract_snapshot_cannot_advance(self):
        self.write('contracts.json',dict(contract_passed_groups=2,failures=[],conflicting_duplicate_exposures=[]))
        with self.assertRaisesRegex(ValueError,'contract audit'):validate_stage('contracts',self.root)

    def test_conflicting_duplicate_is_a_failure(self):
        self.write('contracts.json',dict(contract_passed_groups=3,failures=[],conflicting_duplicate_exposures=['same-key-different-rgb']))
        with self.assertRaisesRegex(ValueError,'contract audit'):validate_stage('contracts',self.root)

    def test_missing_geometry_is_a_failure(self):
        self.write('geometry_all_records.json',dict(checked_group_views=2,unavailable=[{'reason':'missing source mask'}]))
        with self.assertRaisesRegex(ValueError,'geometry evidence'):validate_stage('geometry',self.root)

    def test_geometry_flags_are_retained_for_review(self):
        validate_stage('review_book',self.root)
        self.assertEqual(json.loads((self.root/'geometry_all_records.json').read_text())['flagged_exposures'],1)
        self.assertNotIn('training_quality_certified',json.loads((self.root/'status.json').read_text()))


if __name__=='__main__':unittest.main()
