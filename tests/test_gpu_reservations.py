import json
from pathlib import Path
import tempfile
import unittest
from tools.gpu_reservations import live_reservations


class ReservationTest(unittest.TestCase):
    def test_live_command_reserves_once_and_reused_pid_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);proc=root/'proc';(proc/'123').mkdir(parents=True)
            receipt=root/'receipt.json';receipt.write_text(json.dumps(dict(pid=123,gpu=1,command=['python','render.py'])))
            cmd=proc/'123/cmdline';cmd.write_bytes(b'python\0render.py\0')
            self.assertEqual(len(live_reservations([receipt,receipt],proc)),1)
            cmd.write_bytes(b'python\0unrelated.py\0')
            self.assertEqual(live_reservations([receipt],proc),[])
            cmd.write_bytes(b'')
            self.assertEqual(live_reservations([receipt],proc),[])
            cmd.unlink()
            self.assertEqual(live_reservations([receipt],proc),[])


if __name__=='__main__':unittest.main()
