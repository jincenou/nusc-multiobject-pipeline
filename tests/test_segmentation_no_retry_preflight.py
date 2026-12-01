import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from tools.prepare_supplement_batch import blocked_segmentation_retries
from tools.source_screening_state import sha


class SegmentationNoRetryTests(TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.batch=self.root/'batch';self.batch.mkdir()
        self.row=dict(review_id='r1',instance_token='held')
        policy=self.root/'individual_issue_policy.json'
        ledger=self.root/'deferred.json'
        policy.write_text(json.dumps(dict(scope_root=str(self.root),additional_individual_repair_attempts=0,deferred_objects=str(ledger))))
        ledger.write_text(json.dumps(dict(policy_sha256=sha(policy),objects=[dict(instance_token='held',reason='Prior mask failed')])) )
        for n in range(8):
            s=self.batch/f'gpu{n}';s.mkdir();(s/'sources.json').write_text(json.dumps([self.row]if n==0 else []))

    def test_existing_issue_is_blocked_without_cache(self):
        self.assertEqual([r['instance_token']for r in blocked_segmentation_retries(self.batch)],['held'])

    def test_matching_valid_cache_is_reused(self):
        s=self.batch/'gpu0';(s/'segmentation').mkdir()
        (s/'segmentation/segmentation.json').write_text(json.dumps(dict(input_sha256=sha(s/'sources.json'),assets=[dict(self.row,views=[{'cached':True}])])))
        with patch('tools.prepare_supplement_batch.valid_segment',return_value=True):
            self.assertEqual(blocked_segmentation_retries(self.batch),[])
        with patch('tools.prepare_supplement_batch.valid_segment',return_value=False):
            self.assertEqual(len(blocked_segmentation_retries(self.batch)),1)

    def test_stale_cache_cannot_authorize_retry(self):
        s=self.batch/'gpu0';(s/'segmentation').mkdir()
        (s/'segmentation/segmentation.json').write_text(json.dumps(dict(input_sha256='old-input',assets=[dict(self.row,views=[{}])])))
        self.assertEqual(len(blocked_segmentation_retries(self.batch)),1)

    def test_unrelated_identity_can_run(self):
        (self.batch/'gpu0/sources.json').write_text(json.dumps([dict(review_id='r2',instance_token='fresh')]))
        self.assertEqual(blocked_segmentation_retries(self.batch),[])
