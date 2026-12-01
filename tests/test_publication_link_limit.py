import errno
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.publish_production_dataset import FileVerifier, digest, link_image


class PublicationLinkLimitTests(unittest.TestCase):
    def test_normal_files_share_an_inode(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'source'; target = Path(folder)/'target'
            source.write_bytes(b'fixture')
            link_image(source, target)
            self.assertEqual(source.stat().st_ino, target.stat().st_ino)

    def test_link_limit_copy_is_verified_and_does_not_change_source(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'source'; target = Path(folder)/'target'
            source.write_bytes(b'unchanged mask payload')
            expected = digest(source)
            with patch('tools.publish_production_dataset.os.link',
                       side_effect=OSError(errno.EMLINK, 'link limit')):
                link_image(source, target)
            self.assertNotEqual(source.stat().st_ino, target.stat().st_ino)
            FileVerifier().check(target, expected)
            self.assertEqual(digest(source), expected)
            target.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Hash mismatch'):
                FileVerifier().check(target, expected)

    def test_other_io_errors_do_not_silently_copy(self):
        for code in (errno.EXDEV, errno.ENOSPC, errno.EACCES):
            with self.subTest(errno=code), tempfile.TemporaryDirectory() as folder:
                source = Path(folder)/'source'; target = Path(folder)/'target'
                source.write_bytes(b'fixture')
                with patch('tools.publish_production_dataset.os.link',
                           side_effect=OSError(code, 'failure')):
                    with self.assertRaises(OSError) as caught:
                        link_image(source, target)
                self.assertEqual(caught.exception.errno, code)
                self.assertFalse(target.exists())

    def test_fallback_cannot_overwrite_existing_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/'source'; target = Path(folder)/'target'
            source.write_bytes(b'new'); target.write_bytes(b'existing')
            with patch('tools.publish_production_dataset.os.link',
                       side_effect=OSError(errno.EMLINK, 'link limit')):
                with self.assertRaises(FileExistsError):
                    link_image(source, target)
            self.assertEqual(target.read_bytes(), b'existing')


if __name__ == '__main__':
    unittest.main()
