import subprocess
import unittest
from unittest import mock

from serve import gpucap
from serve.gpucap import GpuCap


def completed(code=0, stderr=""):
    return subprocess.CompletedProcess([], code, stdout="", stderr=stderr)


class CreateTest(unittest.TestCase):
    def test_absent_or_zero_means_no_cap(self):
        self.assertIsNone(gpucap.create(None))
        self.assertIsNone(gpucap.create({}))
        self.assertIsNone(gpucap.create({"gpu_max_mhz": 0}))

    def test_a_number_makes_a_cap(self):
        self.assertEqual(gpucap.create({"gpu_max_mhz": 1000}).max_mhz, 1000)

    def test_bad_values_are_refused(self):
        for bad in (True, "1000", 100, 300, 99999, -5):
            with self.assertRaises(ValueError, msg=repr(bad)):
                gpucap.create({"gpu_max_mhz": bad})


class CapTest(unittest.TestCase):
    def setUp(self):
        self.messages = []
        patcher = mock.patch.object(gpucap.atexit, "register")
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(gpucap.shutil, "which", return_value="/usr/bin/sudo")
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_start_locks_and_stop_resets_once(self):
        cap = GpuCap(1000, log=self.messages.append, helper="/x/helper")
        with mock.patch.object(gpucap.subprocess, "run", return_value=completed()) as run:
            cap.start()
            cap.stop()
            cap.stop()
        calls = [call.args[0] for call in run.call_args_list]
        self.assertEqual(calls, [["/usr/bin/sudo", "-n", "/x/helper", "gpu-lock", "300", "1000"], ["/usr/bin/sudo", "-n", "/x/helper", "gpu-reset"]])

    def test_a_refused_helper_skips_the_cap_and_never_resets(self):
        cap = GpuCap(1000, log=self.messages.append)
        with mock.patch.object(gpucap.subprocess, "run", return_value=completed(1, "sudo: a password is required")) as run:
            cap.start()
            cap.stop()
        self.assertEqual(run.call_count, 1)
        self.assertFalse(cap.active)
        self.assertIn("not applied", self.messages[0])

    def test_a_timed_out_lock_is_still_reset_at_exit(self):
        cap = GpuCap(1000, log=self.messages.append)
        timeout = subprocess.TimeoutExpired("sudo", 15)
        with mock.patch.object(gpucap.subprocess, "run", side_effect=[timeout, completed()]) as run:
            cap.start()
            cap.stop()
        self.assertEqual(run.call_count, 2)
        self.assertFalse(cap.active)

    def test_a_failed_reset_keeps_the_cap_active_for_the_exit_hook(self):
        cap = GpuCap(1000, log=self.messages.append)
        with mock.patch.object(gpucap.subprocess, "run", side_effect=[completed(), completed(1, "boom")]):
            cap.start()
            cap.stop()
        self.assertTrue(cap.active)

    def test_a_failed_reset_tells_how_to_remove_the_limit(self):
        cap = GpuCap(1000, log=self.messages.append)
        with mock.patch.object(gpucap.subprocess, "run", side_effect=[completed(), completed(1, "boom")]):
            cap.start()
            cap.stop()
        self.assertIn("nvidia-smi -rgc", self.messages[-1])


if __name__ == "__main__":
    unittest.main()
