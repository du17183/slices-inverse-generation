import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from time import monotonic

from evidence96 import HERE
from guarded_cpu96 import GeometryDeadline


class HardDeadline(unittest.TestCase):
    def test_process_reaped_and_can_accept_a_new_job(self):
        with TemporaryDirectory(dir=HERE/"runtime",prefix="watchdog_test_") as z:
            folder=Path(z)
            with GeometryDeadline(folder/"workers",mock=True) as sup:
                a=sup.call("ready",1,0,folder/"first",timeout_s=1.)
                self.assertEqual(a["status"],"MOCK_READY")
                started=monotonic()
                b=sup.call("BLOCK",1,0,folder/"b",timeout_s=.25)
                self.assertEqual(b["status"],"TIMEOUT")
                self.assertLess(monotonic()-started,2.)
                self.assertTrue(b["diagnostics"]["dedicated_process_reaped"])
                self.assertIsNone(sup.process)
                self.assertEqual(sup.call("fresh",1,0,folder/"new",timeout_s=1.)["status"],"MOCK_READY")
