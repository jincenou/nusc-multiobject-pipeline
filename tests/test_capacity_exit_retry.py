import tempfile
import unittest
from pathlib import Path
from tools.continue_prepared_scenes import disk_reserve_exit, inherited_capacity_wait


class CapacityRetryTest(unittest.TestCase):
    def test_only_explicit_terminal_disk_exception_retries(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'render.log'
            marker = 'RuntimeError: Disk reserve reached; safe to resume after capacity is available\n'
            log.write_text('traceback\n' + marker)
            self.assertTrue(disk_reserve_exit({'returncode': 1}, log))
            self.assertTrue(inherited_capacity_wait(log, 21.9))
            self.assertFalse(inherited_capacity_wait(log, 22.0))
            self.assertFalse(disk_reserve_exit({'returncode': 0}, log))
            log.write_text(marker + 'RuntimeError: CUDA out of memory\n')
            self.assertFalse(disk_reserve_exit({'returncode': 1}, log))
            self.assertFalse(inherited_capacity_wait(log, 21.9))
            log.unlink()
            self.assertFalse(disk_reserve_exit({'returncode': 1}, log))
