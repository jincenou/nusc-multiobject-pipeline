from pathlib import Path
import tempfile
import unittest
from tools.package_reviewed_supplement import share_identical_review_payload


class PackagePayloadSharingTests(unittest.TestCase):
    def test_identical_preview_bytes_share_storage(self):
        with tempfile.TemporaryDirectory() as folder:
            axis=Path(folder)/'axis.ply';canonical=Path(folder)/'canonical.ply'
            axis.write_bytes(b'immutable payload');canonical.write_bytes(axis.read_bytes())
            self.assertTrue(share_identical_review_payload(canonical,axis))
            self.assertEqual(canonical.stat().st_ino,axis.stat().st_ino)
            self.assertEqual(canonical.read_bytes(),b'immutable payload')

    def test_rotated_payload_is_not_replaced_by_unverified_axis(self):
        with tempfile.TemporaryDirectory() as folder:
            axis=Path(folder)/'axis.ply';canonical=Path(folder)/'canonical.ply'
            axis.write_bytes(b'front A');canonical.write_bytes(b'front B')
            self.assertFalse(share_identical_review_payload(canonical,axis))
            self.assertNotEqual(canonical.stat().st_ino,axis.stat().st_ino)
            self.assertEqual(canonical.read_bytes(),b'front B')


if __name__=='__main__':unittest.main()
