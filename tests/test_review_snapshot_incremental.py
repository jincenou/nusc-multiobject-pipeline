import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from review_publication_snapshot import build


class IncrementalReviewTest(unittest.TestCase):
    def test_new_groups_in_existing_scene_are_sampled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audits = []
            for index in range(2):
                group = root / ('group' + str(index))
                group.mkdir()
                for role in ('alpha', 'gt', 'target', 'input'):
                    Image.new('RGB', (20, 20), 'white').save(group / (role + '.png'))
                audit = group / 'audit.json'
                audit.write_text(json.dumps({'views': [{
                    'camera': 'CAM_FRONT', 'timestamp_us': index,
                    'projected_visible_pixels': 100,
                    'files': {role: {'path': role + '.png'}
                              for role in ('alpha', 'gt', 'target', 'input')}
                }]}))
                audits.append([str(audit), hashlib.sha256(audit.read_bytes()).hexdigest()])
            for name, items in [('prior', audits[:1]), ('next', audits)]:
                run = root / name
                (run / 'audit').mkdir(parents=True)
                (run / 'audit/snapshot.json').write_text(json.dumps({
                    'tasks': [{'scene': 'scene-test', 'audits': items}]}))
            build(root / 'prior')
            build(root / 'next', root / 'prior/review')
            selection = json.loads((root / 'next/review/selection.json').read_text())
            self.assertEqual({row['audit'] for row in selection['rows']},
                             {row[0] for row in audits})
            self.assertIsNone(selection['sheets'][0]['reused_from'])


if __name__ == '__main__':
    unittest.main()
