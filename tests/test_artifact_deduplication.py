import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from deduplicate_artifacts import plan,apply


class ExactContentStorageTests(unittest.TestCase):
    def test_all_aliases_survive_and_different_bytes_do_not_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'a.png';b=root/'b.png';alias=root/'published.png';other=root/'other.png'
            a.write_bytes(b'abcd'*20000);b.write_bytes(a.read_bytes());os.link(b,alias);other.write_bytes(b'efgh'*20000)
            before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
            result=apply(plan([root]));self.assertGreater(result['reclaimed_allocated_bytes'],0)
            self.assertEqual(a.stat().st_ino,b.stat().st_ino);self.assertEqual(b.stat().st_ino,alias.stat().st_ino)
            self.assertNotEqual(other.stat().st_ino,a.stat().st_ino)
            self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()})

    def test_changed_image_cannot_be_replaced_from_stale_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ['a.png','b.png']:(root/name).write_bytes(b'abcd'*20000)
            report=plan([root]);file=Path(report['matches'][0]['duplicates'][0]['paths'][0]);file.write_bytes(b'efgh'*20000)
            with self.assertRaisesRegex(ValueError,'changed'):apply(report)
            self.assertEqual(file.read_bytes(),b'efgh'*20000)

    def test_replay_is_safe_and_does_not_double_count_reclaimed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name in ['a.png','b.png']:(root/name).write_bytes(b'abcd'*20000)
            report=plan([root]);apply(report);result=apply(report)
            self.assertEqual(result['relinked_paths'],0);self.assertEqual(result['reclaimed_allocated_bytes'],0)


if __name__=='__main__':unittest.main()
