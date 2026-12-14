import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from manager import detect as detect_mod
from manager import doctor as doctor_mod
from manager import env as env_mod
from manager import nodejs


class TestManagerNodeJS(unittest.TestCase):
    def test_node_version_range_and_windows_arch_guards(self):
        cases = {
            "/node/v20": ("20.17.0", 20, "x64"),
            "/node/v22": ("22.23.5", 22, "x64"),
            "/node/v24": ("24.22.1", 24, "x64"),
            "/node/v18": ("18.19.0", 18, "x64"),
            "/node/v26": ("26.8.1", 26, "x64"),
            "/node/arm64": ("24.22.1", 24, "arm64"),
        }
        with mock.patch.object(nodejs, "_node_info", side_effect=lambda p: cases[p]):
            with mock.patch.object(nodejs, "IS_WINDOWS", False):
                self.assertEqual(nodejs._usable_major("/node/v20"), 20)
                self.assertEqual(nodejs._usable_major("/node/v22"), 22)
                self.assertEqual(nodejs._usable_major("/node/v24"), 24)
                self.assertIsNone(nodejs._usable_major("/node/v18"))
                self.assertIsNone(nodejs._usable_major("/node/v26"))
                self.assertEqual(nodejs._usable_major("/node/arm64"), 24)
            with mock.patch.object(nodejs, "IS_WINDOWS", True):
                self.assertEqual(nodejs._usable_major("/node/v24"), 24)
                self.assertIsNone(nodejs._usable_major("/node/arm64"))

        with (
            mock.patch.object(nodejs, "which", return_value="/sys/node"),
            mock.patch.object(nodejs, "_node_info", return_value=("26.8.1", 26, "x64")),
        ):
            msg = nodejs.describe_node_issue({"os": "windows", "wsl": None})
            self.assertIn("v26.8.1", msg)
            self.assertIn("v20–v24", msg)

        with (
            mock.patch.object(nodejs, "IS_WINDOWS", True),
            mock.patch.object(nodejs, "which", return_value="C:\\node.exe"),
            mock.patch.object(nodejs, "_node_info", return_value=("24.22.1", 24, "arm64")),
        ):
            msg_arm = nodejs.describe_node_issue({"os": "windows", "wsl": None})
            self.assertIn("arm64", msg_arm)
            self.assertIn("x64", msg_arm)

    def test_detect_wsl_versions(self):
        self.assertEqual(
            detect_mod.detect_wsl(
                os_release="4.4.0-19041-Microsoft",
                proc_version="Linux version 4.4.0-19041-Microsoft (Microsoft@Microsoft.com)",
                env_map={"WSL_DISTRO_NAME": "Ubuntu"},
            ),
            1,
        )
        self.assertEqual(
            detect_mod.detect_wsl(
                os_release="5.15.153.1-microsoft-standard-WSL2",
                proc_version="Linux version 5.15.153.1-microsoft-standard-WSL2",
                env_map={},
            ),
            2,
        )
        self.assertEqual(
            detect_mod.detect_wsl(
                os_release="5.10.0-Microsoft",
                proc_version="Linux version 5.10.0-Microsoft",
                env_map={"WSL_INTEROP": "/run/WSL/10_interop"},
            ),
            2,
        )
        self.assertIsNone(
            detect_mod.detect_wsl(
                os_release="6.8.0-45-generic",
                proc_version="Linux version 6.8.0-45-generic (buildd@lcy02)",
                env_map={},
            )
        )

    def test_ensure_node_wsl1_skips_download_and_post_extract_failure_cleans_up(self):
        with (
            mock.patch.object(nodejs, "have_usable_node", return_value=(None, None)),
            mock.patch.object(nodejs, "which", return_value=None),
            mock.patch.object(nodejs, "download") as mock_dl,
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                changed = nodejs.ensure_node(
                    {"os": "linux", "arch": "x86_64", "wsl": 1}
                )
            self.assertFalse(changed)
            mock_dl.assert_not_called()
            self.assertIn("WSL1 detected", buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            node_dir = os.path.join(tmp, ".node")
            inner_name = "node-v%s-linux-x64" % nodejs.NODE_VERSION

            def fake_extract(_archive, dest):
                bin_dir = os.path.join(dest, inner_name, "bin")
                os.makedirs(bin_dir, exist_ok=True)
                with open(os.path.join(bin_dir, "node"), "w") as f:
                    f.write("#!/bin/sh\n")

            with (
                mock.patch.object(nodejs, "NODE_DIR", node_dir),
                mock.patch.object(nodejs, "IS_WINDOWS", False),
                mock.patch.object(nodejs, "have_usable_node", return_value=(None, None)),
                mock.patch.object(nodejs, "which", return_value=None),
                mock.patch.object(nodejs, "download"),
                mock.patch.object(nodejs, "extract_archive", side_effect=fake_extract),
                mock.patch.object(nodejs, "_node_info", return_value=(None, None, None)),
                mock.patch.object(
                    nodejs.subprocess,
                    "run",
                    side_effect=OSError(8, "Exec format error"),
                ),
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    changed = nodejs.ensure_node(
                        {"os": "linux", "arch": "x86_64", "wsl": None}
                    )
                self.assertFalse(changed)
                self.assertFalse(os.path.exists(node_dir))
                self.assertIn("Exec format error", buf.getvalue())

    def test_ensure_ui_deps_rejects_stale_hash_when_probe_fails_and_clears_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            ui_dir = os.path.join(tmp, "ui")
            os.makedirs(os.path.join(ui_dir, "node_modules"), exist_ok=True)
            with open(os.path.join(ui_dir, "package.json"), "w") as f:
                f.write('{"name":"test-ui"}')
            with open(os.path.join(ui_dir, "package-lock.json"), "w") as f:
                f.write('{"name":"test-ui","lockfileVersion":3}')

            with mock.patch.object(nodejs, "UI_DIR", ui_dir):
                want = nodejs._ui_deps_hash()
                state = {nodejs.UI_STATE_KEY: want}
                failed_probe = {
                    "ok": False,
                    "node_exe": "/usr/bin/node",
                    "node_version": "v22.23.5",
                    "checks": {"sqlite3": {"ok": False, "detail": "missing .node"}},
                    "failed": ["sqlite3"],
                    "error": "sqlite3: missing .node",
                }
                with (
                    mock.patch.object(env_mod, "venv_exists", return_value=True),
                    mock.patch.object(env_mod, "load_state", side_effect=lambda: dict(state)),
                    mock.patch.object(
                        env_mod,
                        "save_state",
                        side_effect=lambda s: (state.clear(), state.update(s)),
                    ),
                    mock.patch.object(nodejs, "find_node", return_value="/usr/bin/node"),
                    mock.patch.object(nodejs, "find_npm", return_value="/usr/bin/npm"),
                    mock.patch.object(nodejs, "run", return_value=(0, "")) as mock_run,
                    mock.patch.object(
                        nodejs, "probe_ui_deps", return_value=failed_probe
                    ) as mock_probe,
                    mock.patch.object(
                        nodejs, "_blocked_install_scripts", return_value=["sqlite3@6.0.1"]
                    ),
                ):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        changed = nodejs.ensure_ui_deps(env={"PATH": "/usr/bin"})
                    self.assertFalse(changed)
                    self.assertNotIn(nodejs.UI_STATE_KEY, state)
                    self.assertEqual(mock_run.call_count, 2)
                    self.assertIn("install", mock_run.call_args_list[0][0][0])
                    self.assertIn("rebuild", mock_run.call_args_list[1][0][0])
                    self.assertGreaterEqual(mock_probe.call_count, 2)
                    self.assertIn("sqlite3@6.0.1", buf.getvalue())

    def test_ensure_ui_deps_repairs_via_rebuild_and_prisma_generate_then_saves_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            ui_dir = os.path.join(tmp, "ui")
            prisma_build = os.path.join(ui_dir, "node_modules", "prisma", "build")
            os.makedirs(prisma_build, exist_ok=True)
            prisma_cli = os.path.join(prisma_build, "index.js")
            with open(prisma_cli, "w") as f:
                f.write("// prisma cli stub\n")
            with open(os.path.join(ui_dir, "package.json"), "w") as f:
                f.write('{"name":"test-ui"}')
            with open(os.path.join(ui_dir, "package-lock.json"), "w") as f:
                f.write('{"name":"test-ui","lockfileVersion":3}')

            with mock.patch.object(nodejs, "UI_DIR", ui_dir):
                want = nodejs._ui_deps_hash()
                state = {}
                probes = [
                    {
                        "ok": False,
                        "failed": ["sqlite3", "prisma_client"],
                        "checks": {},
                        "error": "sqlite3: missing; prisma_client: not generated",
                    },
                    {
                        "ok": False,
                        "failed": ["prisma_client"],
                        "checks": {},
                        "error": "prisma_client: not generated",
                    },
                    {
                        "ok": True,
                        "failed": [],
                        "checks": {
                            "sqlite3": {"ok": True, "detail": "3.52.0"},
                            "prisma_client": {"ok": True, "detail": "6.3.1"},
                        },
                        "error": None,
                    },
                ]
                with (
                    mock.patch.object(env_mod, "venv_exists", return_value=True),
                    mock.patch.object(env_mod, "load_state", side_effect=lambda: dict(state)),
                    mock.patch.object(
                        env_mod,
                        "save_state",
                        side_effect=lambda s: (state.clear(), state.update(s)),
                    ),
                    mock.patch.object(nodejs, "find_node", return_value="/usr/bin/node"),
                    mock.patch.object(nodejs, "find_npm", return_value="/usr/bin/npm"),
                    mock.patch.object(nodejs, "run", return_value=(0, "")) as mock_run,
                    mock.patch.object(nodejs, "probe_ui_deps", side_effect=probes),
                ):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        changed = nodejs.ensure_ui_deps(env={"PATH": "/usr/bin"})
                    self.assertTrue(changed)
                    self.assertEqual(state.get(nodejs.UI_STATE_KEY), want)
                    cmds = [c[0][0] for c in mock_run.call_args_list]
                    self.assertEqual(len(cmds), 3)
                    self.assertEqual(cmds[0][:2], ["/usr/bin/npm", "install"])
                    self.assertEqual(cmds[1][:2], ["/usr/bin/npm", "rebuild"])
                    self.assertEqual(cmds[2], ["/usr/bin/node", prisma_cli, "generate"])

    def test_ui_package_json_allow_scripts_covers_all_lockfile_install_scripts(self):
        pkg_path = os.path.join(nodejs.UI_DIR, "package.json")
        lock_path = os.path.join(nodejs.UI_DIR, "package-lock.json")
        with open(pkg_path, "r", encoding="utf-8") as f:
            pkg = json.load(f)
        with open(lock_path, "r", encoding="utf-8") as f:
            lock = json.load(f)

        allow = pkg.get("allowScripts")
        self.assertIsInstance(allow, dict)

        expected = set()
        for rel_path, meta in (lock.get("packages") or {}).items():
            if not meta.get("hasInstallScript"):
                continue
            parts = rel_path.split("node_modules/")
            name = parts[-1]
            if name:
                expected.add(name)

        self.assertTrue(expected)
        for name in sorted(expected):
            self.assertTrue(
                allow.get(name) is True,
                f"Expected '{name}': true in ui/package.json#allowScripts",
            )
        for key in allow:
            for ch in ("^", "~", ">", "<", "*"):
                self.assertNotIn(ch, key)

    def test_doctor_reports_ui_native_failures_node26_and_wsl1_plus_live_probe(self):
        fake_det = {
            "os": "linux",
            "arch": "x86_64",
            "python": "3.12.0",
            "wsl": 1,
            "nvidia": None,
            "rocm": None,
            "backend": "cpu",
        }
        fake_probe = {
            "ok": False,
            "node_exe": None,
            "node_version": None,
            "checks": {
                "sqlite3": {"ok": False, "detail": "missing node_sqlite3.node"},
                "prisma_engines": {"ok": True, "detail": "libquery_engine.node"},
                "prisma_client": {"ok": True, "detail": "6.3.1"},
                "sharp": {"ok": True, "detail": "0.34.5"},
            },
            "failed": ["sqlite3"],
            "error": "sqlite3: missing node_sqlite3.node",
        }
        with (
            mock.patch.object(detect_mod, "detect", return_value=fake_det),
            mock.patch.object(env_mod, "venv_exists", return_value=True),
            mock.patch.object(env_mod, "torch_stack", return_value={}),
            mock.patch.object(env_mod, "torch_matches", return_value=False),
            mock.patch.object(env_mod, "load_state", return_value={nodejs.UI_STATE_KEY: "abc"}),
            mock.patch.object(nodejs, "have_usable_node", return_value=(None, None)),
            mock.patch.object(nodejs, "which", return_value="/usr/bin/node"),
            mock.patch.object(nodejs, "_node_info", return_value=("26.8.1", 26, "x64")),
            mock.patch.object(nodejs, "IS_LINUX", True),
            mock.patch.object(nodejs, "probe_ui_deps", return_value=fake_probe),
            mock.patch.object(doctor_mod.gitops, "current_branch", return_value="exp/test"),
            mock.patch.object(doctor_mod.gitops, "current_commit", return_value="3aae848"),
            mock.patch.object(doctor_mod.gitops, "is_dirty", return_value=False),
        ):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                doctor_mod.run_doctor()
            out = buf.getvalue()
            self.assertIn("WSL1", out)
            self.assertIn("[FAIL] node", out)
            self.assertIn("[FAIL] ui sqlite3", out)
            self.assertIn("[FAIL] ui deps state", out)

        if os.path.isdir(os.path.join(nodejs.UI_DIR, "node_modules")) and nodejs.find_node():
            live = nodejs.probe_ui_deps()
            self.assertTrue(live["ok"], msg=str(live))
            self.assertTrue(live["checks"]["sqlite3"]["ok"])
            self.assertTrue(live["checks"]["prisma_engines"]["ok"])
            self.assertTrue(live["checks"]["prisma_client"]["ok"])
            self.assertTrue(live["checks"]["sharp"]["ok"])


if __name__ == "__main__":
    unittest.main()
