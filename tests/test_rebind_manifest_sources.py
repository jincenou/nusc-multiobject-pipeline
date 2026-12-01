import tempfile
import unittest
from pathlib import Path
from tools.rebind_manifest_sources import rebind_row


class SourceRebindingTest(unittest.TestCase):
    def test_matching_filename_cannot_hide_different_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, content in [('original', b'real-exposure'), ('alias', b'wrong-exposure')]:
                (root/name).mkdir()
                (root/name/'exposure.jpg').write_bytes(content)
            row = dict(sample_data_token='token', camera='CAM_FRONT', timestamp_us=123,
                       source=str(root/'original/exposure.jpg'))
            cache = dict(rows={'token': dict(channel='CAM_FRONT', timestamp=123, filename='exposure.jpg')},
                         images=[root/'alias/exposure.jpg'])
            with self.assertRaisesRegex(ValueError, 'different image bytes'):
                rebind_row(row, cache, {'exposure.jpg': [0]})

    def test_camera_and_exposure_identity_are_not_inferred_from_filename(self):
        row = dict(sample_data_token='token', camera='CAM_FRONT', timestamp_us=123)
        cache = dict(rows={'token': dict(channel='CAM_BACK', timestamp=123)})
        with self.assertRaisesRegex(ValueError, 'physical exposure'):
            rebind_row(row, cache, {})

    def test_duplicate_filename_does_not_choose_first_camera(self):
        row = dict(sample_data_token='token', camera='CAM_FRONT', timestamp_us=123, source='/a/x.jpg')
        cache = dict(rows={'token': dict(channel='CAM_FRONT', timestamp=123, filename='x.jpg')})
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            rebind_row(row, cache, {'x.jpg': [0, 1]})


if __name__ == '__main__':
    unittest.main()
