import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from retire_excluded_scene import apply, guards, inventory, save


class RetirementTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.scene = 'scene-0057'
        self.folder = self.root / 'scenes' / self.scene
        self.group = self.folder / 'rendered/groups/group'
        self.group.mkdir(parents=True)
        (self.root / 'control').mkdir()
        (self.root / 'STOP_AFTER_CURRENT').touch()
        save(self.root / 'control/user_pause.json', dict(reason='user_pause'))
        save(self.folder / 'exclusion.json', dict(scene=self.scene,
             status='excluded_by_user', existing_pairs_eligible=False))
        views = []
        for i in range(6):
            content = ('image ' + str(i)).encode()
            digest = hashlib.sha256(content).hexdigest()
            blob = self.folder / 'rendered/blobs' / digest[:2] / (digest + '.png')
            blob.parent.mkdir(parents=True, exist_ok=True)
            blob.write_bytes(content)
            path = self.group / f'CAM_{i}_input.png'
            os.link(blob, path)
            views.append(dict(files=dict(input=dict(path=path.name, sha256=digest))))
        save(self.group / 'audit.json', dict(scene=self.scene, views=views))
        self.original_audit = (self.group / 'audit.json').read_bytes()
        self.plan_path = self.root / 'control/plan.json'

    def plan(self):
        plan = inventory(self.root, self.scene)
        save(self.plan_path, plan)
        return plan

    def test_external_hardlink_and_unrelated_blob_survive(self):
        external = self.root / 'published.png'
        os.link(self.group / 'CAM_0_input.png', external)
        unrelated = self.folder / 'rendered/blobs/unrelated.png'
        unrelated.write_bytes(b'retain')
        with guards(self.root, self.scene):
            plan = self.plan()
            result = apply(self.root, self.plan_path, plan)
        self.assertEqual(result['state'], 'completed')
        self.assertEqual(result['remaining_planned_images'], 0)
        self.assertEqual(external.read_bytes(), b'image 0')
        self.assertEqual(unrelated.read_bytes(), b'retain')
        self.assertFalse((self.group / 'audit.json').exists())
        self.assertEqual((self.group / 'audit.retired.json').read_bytes(), self.original_audit)
        self.assertEqual(json.loads((self.group / 'retirement.json').read_text())['state'], 'retired')
        self.assertEqual(apply(self.root, self.plan_path, plan), result)

    def test_changed_inventory_aborts_before_any_deletion(self):
        plan = self.plan()
        (self.group / 'CAM_5_input.png').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            apply(self.root, self.plan_path, plan)
        self.assertEqual(len(list(self.group.glob('*.png'))), 6)

    def test_symlink_is_rejected(self):
        image = self.group / 'CAM_0_input.png'
        image.unlink()
        image.symlink_to(self.group / 'CAM_1_input.png')
        with self.assertRaises(ValueError):
            self.plan()

    def test_active_lock_and_audit_snapshot_refuse_cleanup(self):
        with (self.root / '.service.lock').open('a') as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                with guards(self.root, self.scene):
                    self.fail('acquired active lock')
        snapshot = self.root / 'reviews/full/snapshot.json'
        snapshot.parent.mkdir(parents=True)
        save(snapshot, dict(tasks=[dict(scene=self.scene)]))
        with self.assertRaises(ValueError):
            with guards(self.root, self.scene):
                self.fail('invalidated audit snapshot')

    def test_interrupted_apply_resumes_saved_plan(self):
        plan = self.plan()
        unlink = Path.unlink
        calls = 0
        def interrupt(path, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise OSError('simulated interruption')
            return unlink(path, *args, **kwargs)
        with patch.object(Path, 'unlink', interrupt):
            with self.assertRaises(OSError):
                apply(self.root, self.plan_path, plan)
        result = apply(self.root, self.plan_path, plan)
        self.assertEqual(result['state'], 'completed')
        self.assertEqual(result['remaining_planned_images'], 0)
        self.assertEqual((self.group / 'audit.retired.json').read_bytes(), self.original_audit)


if __name__ == '__main__':
    unittest.main()
