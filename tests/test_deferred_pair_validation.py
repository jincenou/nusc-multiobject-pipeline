import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from deferred_pair_validation import training_gate


class DeferredValidationTests(unittest.TestCase):
    def test_waits_for_every_scene_and_actual_process_exit(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); ckpt = root/'step-000030000.ckpt'; ckpt.write_bytes(b'fixture')
            states = root/'state.json'
            spec = dict(training_states=[str(states)], expected_scenes=['a','b'])
            done = dict(status='trained_pending_audit', checkpoint=str(ckpt), attempts=[dict(pid=100,exit_code=0)])
            states.write_text(json.dumps(dict(jobs={'a':done, 'b':dict(status='running')})))
            with patch('deferred_pair_validation.os.kill') as kill:
                self.assertFalse(training_gate(spec)[0]); kill.assert_not_called()
            states.write_text(json.dumps(dict(jobs={'a':done, 'b':done})))
            with patch('deferred_pair_validation.os.kill'):
                self.assertEqual(training_gate(spec)[1], 'waiting_for_trainer_exit')
            with patch('deferred_pair_validation.os.kill', side_effect=ProcessLookupError):
                self.assertTrue(training_gate(spec)[0])
                ckpt.unlink()
                self.assertEqual(training_gate(spec)[1], 'hold_missing_final_checkpoint')

    def test_replacement_queue_overrides_intentional_old_failures(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); old = root/'old.json'; new = root/'new.json'
            old.write_text(json.dumps(dict(jobs={'a':dict(status='failed')})))
            new.write_text(json.dumps(dict(jobs={'a':dict(status='running')})))
            spec = dict(training_states=[str(old),str(new)], expected_scenes=['a','b'])
            self.assertEqual(training_gate(spec)[2], {'running':1, 'missing':1})
            new.write_text('{partial')
            self.assertEqual(training_gate(spec)[1], 'training_state_unavailable')
