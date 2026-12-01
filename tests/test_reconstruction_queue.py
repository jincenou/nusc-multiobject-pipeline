import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location('reconstruction_queue', Path(__file__).resolve().parents[1] / 'tools/reconstruction_queue.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)
train_spec = importlib.util.spec_from_file_location('train_reconstruction', Path(__file__).resolve().parents[1] / 'tools/train_reconstruction.py')
train = importlib.util.module_from_spec(train_spec)
train_spec.loader.exec_module(train)


class ReconstructionQueueTests(unittest.TestCase):
    def test_partial_checkpoint_is_not_a_resume_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            good = root / 'step-000002000.ckpt'
            with zipfile.ZipFile(good, 'w') as z:
                z.writestr('archive/data.pkl', b'checkpoint metadata')
            (root / 'step-000004000.ckpt').write_bytes(b'partial write')
            self.assertEqual(queue.checkpoint(root), good)
            self.assertIsNone(queue.checkpoint(root, 30000))
            self.assertEqual(queue.checkpoint(root, 2000), good)

    def test_zip_without_tensor_metadata_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with zipfile.ZipFile(root / 'step-000030000.ckpt', 'w') as z:
                z.writestr('unrelated.txt', b'not a checkpoint')
            self.assertIsNone(queue.checkpoint(root))

    def test_gpu_ids_are_not_assumed_contiguous(self):
        with patch.object(queue.subprocess, 'run', return_value=SimpleNamespace(stdout='0, 2000\n3, 48000\n')):
            self.assertEqual(queue.free_gpus(), {0: 2000, 3: 48000})

    def test_followup_waits_for_initial_wave_and_fails_closed(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'status.json'
            self.assertEqual(queue.external_busy_gpus([path], range(8)), set(range(8)))
            path.write_text(json.dumps({'jobs': {
                'first': {'status': 'running', 'attempts': [{'gpu': 3}]},
                'done': {'status': 'trained_pending_audit', 'attempts': [{'gpu': 1}]}}}))
            self.assertEqual(queue.external_busy_gpus([path], range(8)), {3})
            path.write_text('{incomplete')
            self.assertEqual(queue.external_busy_gpus([path], range(8)), set(range(8)))

    def test_resume_keeps_final_step_instead_of_adding_another_full_run(self):
        self.assertEqual(train.remaining_iterations(30001, 2001), 28000)
        self.assertEqual(train.remaining_iterations(30001, 0), 30001)
        with self.assertRaises(ValueError):
            train.remaining_iterations(30001, 30001)

    def test_parallel_setup_uses_another_slot_and_releases_it(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'lease'
            with train.setup_lease(path, 3) as first:
                with train.setup_lease(path, 3) as second:
                    self.assertNotEqual(first, second)
                with train.setup_lease(path, 3) as reused:
                    self.assertEqual(second, reused)


if __name__ == '__main__':
    unittest.main()
