import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools.source_screening_state import sha,capture_identity
from tools.capture_execution_membership import effective_frames,validate_contract_membership


class CaptureExecutionMembershipTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.tokens=['a'*32,'b'*32,'c'*32]
        cameras=['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT']
        self.frame=dict(frame_index=0,capture_group_key='g',timestamp_us=1000000,
            exposures=[dict(camera=c,sample_data_token=str(i)*32,timestamp_us=1000000+i) for i,c in enumerate(cameras)],
            source_qualified_instances=self.tokens.copy())
        self.original=dict(scene='scene-test',source_membership_review_complete=True,frames=[self.frame])
        self.source=self.put('source.json',self.original);self.evidence=self.put('geometry.json',dict(state='checked'))
        self.key=capture_identity(dict(scene='scene-test',**self.frame))
        self.decision=dict(capture_id=self.key,source_qualified_instances=self.tokens.copy(),final_members=self.tokens[:2],
            outcomes={t:dict(state='usable' if i<2 else 'excluded',reason='geometry_unusable' if i==2 else 'bound',evidence=[self.evidence])
                for i,t in enumerate(self.tokens)})
        self.execution=dict(schema_version=1,policy='all_terminal_usable_members_once',source_review=self.source,captures=[self.decision])

    def put(self,name,value):
        path=self.root/name;path.write_text(json.dumps(value));return dict(path=str(path),sha256=sha(path))

    def review(self):
        return dict(self.original,derived_from_source_review=self.source,execution_membership=self.put('execution.json',self.execution))

    def test_explicit_failure_keeps_source_membership_and_all_usable_members(self):
        review=self.review();before=copy.deepcopy(review)
        frames=effective_frames(review)
        self.assertEqual(frames[0]['source_qualified_instances'],self.tokens[:2])
        self.assertEqual(frames[0]['original_source_qualified_instances'],self.tokens)
        self.assertEqual(review,before)

    def test_ready_member_cannot_be_dropped(self):
        self.decision['outcomes'][self.tokens[2]]['state']='usable'
        with self.assertRaisesRegex(ValueError,'every usable'):effective_frames(self.review())

    def test_pending_member_is_not_a_terminal_exclusion(self):
        self.decision['outcomes'][self.tokens[2]]['state']='pending'
        with self.assertRaisesRegex(ValueError,'Pending work'):effective_frames(self.review())

    def test_missing_outcome_and_changed_evidence_are_rejected(self):
        del self.decision['outcomes'][self.tokens[2]]
        with self.assertRaisesRegex(ValueError,'Every source-qualified'):effective_frames(self.review())
        self.setUp()
        review=self.review();Path(self.evidence['path']).write_text('{}')
        with self.assertRaisesRegex(ValueError,'evidence changed'):effective_frames(review)

    def test_contract_must_match_final_members_and_exposures(self):
        review=self.review();contract=dict(captures=[dict(scene='scene-test',timestamp_us=1000000,
            exposures=self.frame['exposures'],members=self.tokens[:2],eligible_instances=self.tokens[:2])])
        validate_contract_membership(review,contract)
        contract['captures'][0]['members']=self.tokens
        with self.assertRaisesRegex(ValueError,'differs'):validate_contract_membership(review,contract)

    def test_legacy_reviews_keep_existing_member_semantics(self):
        self.assertEqual(effective_frames(self.original),[self.frame])


if __name__=='__main__':unittest.main()
