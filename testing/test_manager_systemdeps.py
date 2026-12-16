import contextlib
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from manager import systemdeps


class TestManagerSystemDeps(unittest.TestCase):
    def test_non_linux_needs_no_host_package_work(self):
        with (
            mock.patch.object(systemdeps, "IS_LINUX", False),
            mock.patch.object(systemdeps.subprocess, "run") as run,
        ):
            self.assertTrue(systemdeps.ensure_image_runtime())
            self.assertEqual(
                systemdeps.image_runtime_status(),
                (True, "not required on this platform"),
            )
            run.assert_not_called()

    def test_root_apt_repairs_missing_libgl_and_verifies_cv2(self):
        probes = [
            (False, "libGL.so.1: cannot open shared object file"),
            (True, "cv2 4.10.0"),
        ]
        with (
            mock.patch.object(systemdeps, "IS_LINUX", True),
            mock.patch.object(systemdeps, "image_runtime_status", side_effect=probes),
            mock.patch.object(
                systemdeps,
                "_package_manager",
                return_value=("apt-get", "/usr/bin/apt-get"),
            ),
            mock.patch.object(systemdeps, "_privilege_prefix", return_value=[]),
            mock.patch.object(
                systemdeps.subprocess,
                "run",
                return_value=SimpleNamespace(returncode=0),
            ) as run,
        ):
            self.assertTrue(systemdeps.ensure_image_runtime())

        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[0], ["/usr/bin/apt-get", "update"])
        self.assertEqual(
            commands[1],
            ["/usr/bin/apt-get", "install", "-y", "libgl1", "libglib2.0-0"],
        )

    def test_unprivileged_host_prints_exact_manual_repair(self):
        with (
            mock.patch.object(systemdeps, "IS_LINUX", True),
            mock.patch.object(
                systemdeps,
                "image_runtime_status",
                return_value=(False, "libGL.so.1 missing"),
            ),
            mock.patch.object(
                systemdeps,
                "_package_manager",
                return_value=("apt-get", "/usr/bin/apt-get"),
            ),
            mock.patch.object(systemdeps, "_privilege_prefix", return_value=None),
            mock.patch.object(systemdeps.os, "geteuid", return_value=1000, create=True),
        ):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertFalse(systemdeps.ensure_image_runtime())
        self.assertIn(
            "sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0",
            output.getvalue(),
        )

    def test_dry_run_describes_package_commands_without_running_them(self):
        with (
            mock.patch.object(systemdeps, "IS_LINUX", True),
            mock.patch.object(
                systemdeps,
                "image_runtime_status",
                return_value=(False, "libGL.so.1 missing"),
            ),
            mock.patch.object(systemdeps, "_package_manager", return_value=("apk", "/sbin/apk")),
            mock.patch.object(systemdeps, "_privilege_prefix", return_value=[]),
            mock.patch.object(systemdeps.subprocess, "run") as run,
        ):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertTrue(systemdeps.ensure_image_runtime(dry_run=True))
        run.assert_not_called()
        self.assertIn("/sbin/apk install -y mesa-gl glib", output.getvalue())


if __name__ == "__main__":
    unittest.main()
