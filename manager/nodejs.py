"""Local (never global) Node.js provisioning into <repo>/.node/.

A system Node in v20..v24 is used when present; otherwise an official portable
build is downloaded next to the repo (same approach run_mac.zsh already uses).
Nothing is ever installed system-wide.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile

from .util import (
    IS_LINUX,
    IS_MAC,
    IS_WINDOWS,
    REPO_ROOT,
    clean_env,
    download,
    extract_archive,
    file_hash,
    info,
    ok,
    run,
    warn,
    which,
)

NODE_DIR = os.path.join(REPO_ROOT, ".node")
# Node 24 is the pinned LTS line; untested newer majors (e.g. Node 26) may
# lack prebuilt sqlite3 binaries and trigger failing native source builds.
NODE_VERSION = "24.22.1"
MIN_NODE_MAJOR = 20
MAX_NODE_MAJOR = 24

UI_DIR = os.path.join(REPO_ROOT, "ui")
UI_STATE_KEY = "ui_deps_hash"
UI_NATIVE_REBUILD_PACKAGES = (
    "sqlite3",
    "prisma",
    "@prisma/engines",
    "@prisma/client",
    "sharp",
)

_UI_PROBE_JS = r"""
const fs = require('fs');
const path = require('path');
const checks = {};

try {
  const s = require('sqlite3');
  checks.sqlite3 = { ok: true, detail: s.VERSION || 'loaded' };
} catch (e) {
  checks.sqlite3 = { ok: false, detail: e && e.message ? e.message : String(e) };
}

try {
  const engDir = path.dirname(require.resolve('@prisma/engines/package.json'));
  const engFiles = fs.readdirSync(engDir);
  const qEngine = engFiles.find(f => f.includes('query_engine') && f.endsWith('.node'));
  checks.prisma_engines = qEngine
    ? { ok: true, detail: qEngine }
    : { ok: false, detail: 'missing query_engine .node binary in @prisma/engines' };
} catch (e) {
  checks.prisma_engines = { ok: false, detail: e && e.message ? e.message : String(e) };
}

try {
  const { PrismaClient, Prisma } = require('@prisma/client');
  if (typeof PrismaClient !== 'function') {
    throw new Error('PrismaClient export is not a constructor');
  }
  new PrismaClient();
  const dotDir = path.dirname(require.resolve('.prisma/client'));
  const dotFiles = fs.readdirSync(dotDir);
  const dotEngine = dotFiles.find(f => f.includes('query_engine') && f.endsWith('.node'));
  if (!dotEngine) {
    throw new Error('missing generated query_engine .node binary in .prisma/client');
  }
  const ver = Prisma && Prisma.prismaVersion && Prisma.prismaVersion.client
    ? Prisma.prismaVersion.client
    : 'loaded';
  checks.prisma_client = { ok: true, detail: ver };
} catch (e) {
  checks.prisma_client = { ok: false, detail: e && e.message ? e.message : String(e) };
}

try {
  const searchPaths = [process.cwd()];
  try {
    searchPaths.unshift(path.dirname(require.resolve('next/package.json')));
  } catch (_) {}
  let sharpPath = null;
  try {
    sharpPath = require.resolve('sharp', { paths: searchPaths });
  } catch (_) {}
  if (!sharpPath) {
    checks.sharp = { ok: true, optional: true, detail: 'not installed (optional)' };
  } else {
    const sharpMod = require(sharpPath);
    if (typeof sharpMod !== 'function') {
      throw new Error('sharp loaded but did not export a function');
    }
    const sVer = sharpMod.versions && sharpMod.versions.sharp ? sharpMod.versions.sharp : 'loaded';
    checks.sharp = { ok: true, detail: sVer };
  }
} catch (e) {
  checks.sharp = { ok: false, detail: e && e.message ? e.message : String(e) };
}

console.log(JSON.stringify({ node_version: process.version, checks }));
"""


def node_bin_dir():
    # windows zips have node.exe/npm.cmd at the archive root; unix under bin/
    return NODE_DIR if IS_WINDOWS else os.path.join(NODE_DIR, "bin")


def local_node_exe():
    return os.path.join(node_bin_dir(), "node.exe" if IS_WINDOWS else "node")


def _node_info(exe):
    """(version, major, arch) for a node executable, e.g. ('24.22.1', 24, 'x64'),
    or (None, None, None)."""
    try:
        out = subprocess.run(
            [exe, "-p", "process.version + ' ' + process.arch"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        if out.returncode != 0:
            return None, None, None
        version, arch = out.stdout.decode().strip().split()  # v24.22.1 x64
        version = version.lstrip("v")
        return version, int(version.split(".")[0]), arch
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None, None, None


def _usable_major(exe):
    """Version if this node can run the UI, else None.

    Requires Node v20..v24 (newer untested majors like v26 often lack prebuilt
    sqlite3 bindings). On Windows only an x64 node qualifies — the UI's native
    modules resolve for the node process arch and Prisma ships no windows-arm64
    query engine, so a native ARM64 node loads the UI but dies on the first DB
    call. The x64 node runs under emulation on ARM hosts.
    """
    _, major, arch = _node_info(exe)
    if major is None or major < MIN_NODE_MAJOR or major > MAX_NODE_MAJOR:
        return None
    if IS_WINDOWS and arch != "x64":
        return None
    return major


def has_working_local_node():
    """True when <repo>/.node/ holds an executable, supported Node runtime."""
    local = local_node_exe()
    return os.path.isfile(local) and _usable_major(local) is not None


def _dist_url(detection):
    arch = detection["arch"]
    if detection["os"] == "linux":
        plat = "linux-arm64" if arch == "aarch64" else "linux-x64"
        ext = "tar.xz"
    elif detection["os"] == "mac":
        plat = "darwin-arm64" if arch == "arm64" else "darwin-x64"
        ext = "tar.gz"
    elif detection["os"] == "windows":
        # win-x64 even on ARM hosts: Prisma has no windows-arm64 engine, so an
        # arm64 node can't run the UI (see _usable_major); x64 node emulates fine
        plat = "win-x64"
        ext = "zip"
    else:
        return None, None
    name = "node-v%s-%s" % (NODE_VERSION, plat)
    return "https://nodejs.org/dist/v%s/%s.%s" % (NODE_VERSION, name, ext), name


def have_usable_node():
    """(exe, major) for the best available node: local .node/ first, then system."""
    local = local_node_exe()
    if os.path.isfile(local):
        major = _usable_major(local)
        if major is not None:
            return local, major
    system = which("node")
    if system:
        major = _usable_major(system)
        if major is not None:
            return system, major
    return None, None


def local_node_stale():
    """True when the portable copy exists but isn't the pinned NODE_VERSION."""
    local = local_node_exe()
    if not os.path.isfile(local):
        return False
    version, _, _ = _node_info(local)
    return version != NODE_VERSION


def describe_node_issue(detection=None):
    """Human-readable explanation when no supported Node.js runtime is found."""
    from . import detect as detect_mod

    wsl = detection.get("wsl") if detection is not None else detect_mod.detect_wsl()
    is_linux_wsl1 = (
        (detection.get("os") == "linux" if detection is not None else IS_LINUX)
        and wsl == 1
    )
    if is_linux_wsl1:
        return (
            "WSL1 detected — WSL1 cannot execute the pinned portable Linux Node v%s binary "
            "(Exec format error) and does not support CUDA. Upgrade to WSL2 "
            "(`wsl --set-version <distro> 2`), run natively on Windows, or install a "
            "WSL1-compatible Node v%d–v%d"
            % (NODE_VERSION, MIN_NODE_MAJOR, MAX_NODE_MAJOR)
        )
    system = which("node")
    if system:
        version, major, arch = _node_info(system)
        if major is None:
            return "system Node.js at %s failed to execute" % system
        if IS_WINDOWS and arch and arch != "x64":
            return (
                "system Node.js is %s (Windows UI needs x64; manager sync installs local x64 v%s)"
                % (arch, NODE_VERSION)
            )
        if major > MAX_NODE_MAJOR:
            return (
                "system Node.js is v%s (above supported v%d–v%d range; manager sync installs local v%s)"
                % (version, MIN_NODE_MAJOR, MAX_NODE_MAJOR, NODE_VERSION)
            )
        if major < MIN_NODE_MAJOR:
            return (
                "system Node.js is v%s (requires v%d–v%d; manager sync installs local v%s)"
                % (version, MIN_NODE_MAJOR, MAX_NODE_MAJOR, NODE_VERSION)
            )
    if os.path.isfile(local_node_exe()):
        return "local Node.js at %s is unusable or failed to run" % local_node_exe()
    return "none in v%d–v%d found (manager sync installs local v%s)" % (
        MIN_NODE_MAJOR,
        MAX_NODE_MAJOR,
        NODE_VERSION,
    )


def ensure_node(detection, dry_run=False):
    exe, major = have_usable_node()
    if exe == local_node_exe() and local_node_stale():
        # the portable copy is ours to keep current (security releases)
        version, _, _ = _node_info(exe)
        info(
            "Portable Node.js v%s at %s is behind the pinned v%s — reinstalling."
            % (version, NODE_DIR, NODE_VERSION)
        )
    elif exe:
        ok("Node.js v%d found (%s)." % (major, exe))
        return False
    system = which("node")
    if system:
        version, sys_major, arch = _node_info(system)
        if sys_major is None:
            info("System Node.js at %s failed to execute — installing a local copy." % system)
        elif IS_WINDOWS and arch and arch != "x64":
            info(
                "System Node.js is %s but the UI needs an x64 node on Windows "
                "(Prisma has no windows-arm64 engine) — installing a local x64 "
                "copy." % arch
            )
        elif sys_major > MAX_NODE_MAJOR:
            info(
                "System Node.js is v%s (above supported v%d–v%d range for UI native addons) — installing local v%s."
                % (version, MIN_NODE_MAJOR, MAX_NODE_MAJOR, NODE_VERSION)
            )
        elif sys_major < MIN_NODE_MAJOR:
            info(
                "System Node.js is v%s (requires v%d–v%d) — installing local v%s."
                % (version, MIN_NODE_MAJOR, MAX_NODE_MAJOR, NODE_VERSION)
            )
    if detection.get("os") == "linux" and detection.get("wsl") == 1:
        warn(
            "WSL1 detected — portable Linux Node v%s fails under WSL1 with Exec format error, "
            "and CUDA requires WSL2. Upgrade this distro to WSL2 (`wsl --set-version <distro> 2`), "
            "run natively on Windows, or install a WSL1-compatible system Node (v%d–v%d)."
            % (NODE_VERSION, MIN_NODE_MAJOR, MAX_NODE_MAJOR)
        )
        return False
    url, inner_name = _dist_url(detection)
    if url is None:
        warn(
            "No portable Node.js build for this platform — install Node v%d–v%d manually."
            % (MIN_NODE_MAJOR, MAX_NODE_MAJOR)
        )
        return False
    if dry_run:
        info(
            "[dry-run] would install portable Node.js v%s into %s"
            % (NODE_VERSION, NODE_DIR)
        )
        return False
    tmp = tempfile.mkdtemp(prefix="aitk_node_")
    try:
        archive = os.path.join(tmp, os.path.basename(url))
        download(url, archive, label="node v%s" % NODE_VERSION)
        extract_archive(archive, tmp)
        inner = os.path.join(tmp, inner_name)
        if not os.path.isdir(inner):
            warn("Unexpected Node.js archive layout — skipping node install.")
            return False
        if os.path.isdir(NODE_DIR):
            shutil.rmtree(NODE_DIR)
        shutil.move(inner, NODE_DIR)
        ver, _, _ = _node_info(local_node_exe())
        if ver is None:
            err_detail = ""
            try:
                chk = subprocess.run(
                    [local_node_exe(), "-v"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=15,
                )
                err_text = (chk.stderr or chk.stdout or b"").decode("utf-8", errors="replace").strip()
                err_detail = err_text or ("exit code %d" % chk.returncode)
            except OSError as e:
                err_detail = str(e)
            except subprocess.TimeoutExpired:
                err_detail = "timed out"
            shutil.rmtree(NODE_DIR, ignore_errors=True)
            warn(
                "Portable Node.js v%s at %s could not execute (%s) — removed broken copy."
                % (NODE_VERSION, NODE_DIR, err_detail)
            )
            return False
        ok("Portable Node.js v%s installed at %s" % (ver, NODE_DIR))
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- ui deps


def npm_env():
    """Scrubbed env with a working local .node/ ahead of PATH."""
    env = clean_env()
    if has_working_local_node() and os.path.isdir(node_bin_dir()):
        env["PATH"] = node_bin_dir() + os.pathsep + env.get("PATH", "")
    return env


def find_node(env=None):
    """Node executable if a supported copy is available, else None."""
    if has_working_local_node():
        return local_node_exe()
    if env is not None and env.get("PATH") is not None:
        sys_node = shutil.which("node", path=env.get("PATH"))
        if sys_node and _usable_major(sys_node) is not None:
            return sys_node
    exe, _ = have_usable_node()
    return exe


def find_npm(env=None):
    """npm from the local .node/ copy when we installed one, else the system."""
    path = (env or npm_env()).get("PATH")
    return shutil.which("npm.cmd" if IS_WINDOWS else "npm", path=path)


def probe_ui_deps(env=None, ui_dir=None):
    """Load-test native and generated UI Node dependencies (sqlite3, Prisma, sharp).

    Returns a dict with keys: ok, node_exe, node_version, checks, failed, error.
    """
    ui_root = ui_dir or UI_DIR
    node_modules = os.path.join(ui_root, "node_modules")
    if not os.path.isdir(node_modules):
        return {
            "ok": False,
            "node_exe": None,
            "node_version": None,
            "checks": {},
            "failed": ["node_modules"],
            "error": "ui/node_modules not installed",
        }
    node_exe = find_node(env)
    if not node_exe:
        return {
            "ok": False,
            "node_exe": None,
            "node_version": None,
            "checks": {},
            "failed": ["node"],
            "error": describe_node_issue(),
        }
    probe_env = env if env is not None else npm_env()
    try:
        out = subprocess.run(
            [node_exe, "-e", _UI_PROBE_JS],
            cwd=ui_root,
            env=probe_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )
    except OSError as e:
        return {
            "ok": False,
            "node_exe": node_exe,
            "node_version": None,
            "checks": {},
            "failed": ["node"],
            "error": "failed to invoke Node (%s): %s" % (node_exe, e),
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "node_exe": node_exe,
            "node_version": None,
            "checks": {},
            "failed": ["probe"],
            "error": "UI dependency probe timed out",
        }
    stdout_text = out.stdout.decode("utf-8", errors="replace").strip()
    stderr_text = out.stderr.decode("utf-8", errors="replace").strip()
    if out.returncode != 0:
        return {
            "ok": False,
            "node_exe": node_exe,
            "node_version": None,
            "checks": {},
            "failed": ["probe"],
            "error": stderr_text or stdout_text or ("probe exited %d" % out.returncode),
        }
    try:
        data = json.loads(stdout_text)
    except ValueError as e:
        return {
            "ok": False,
            "node_exe": node_exe,
            "node_version": None,
            "checks": {},
            "failed": ["probe"],
            "error": "invalid probe output (%s)" % e,
        }
    checks = data.get("checks") or {}
    failed = [k for k, v in checks.items() if not v.get("ok")]
    err = None
    if failed:
        err = "; ".join(
            "%s: %s" % (k, checks[k].get("detail") or "failed") for k in failed
        )
    return {
        "ok": len(failed) == 0,
        "node_exe": node_exe,
        "node_version": data.get("node_version"),
        "checks": checks,
        "failed": failed,
        "error": err,
    }


def _blocked_install_scripts(npm, env, ui_dir=None):
    """Best-effort detection of packages blocked by npm 12 allowScripts."""
    if not npm:
        return []
    ui_root = ui_dir or UI_DIR
    try:
        out = subprocess.run(
            [npm, "install-scripts", "ls", "--json"],
            cwd=ui_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    text = (out.stdout or b"").decode("utf-8", errors="replace").strip()
    if not text:
        return []
    names = []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, str):
                    names.append(item)
                elif isinstance(item, dict) and item.get("name"):
                    names.append(str(item["name"]))
        elif isinstance(parsed, dict):
            if "error" in parsed:
                return []
            blocked = parsed.get("blocked") or parsed.get("unreviewed")
            if isinstance(blocked, list):
                for item in blocked:
                    if isinstance(item, str):
                        names.append(item)
                    elif isinstance(item, dict) and item.get("name"):
                        names.append(str(item["name"]))
            elif isinstance(blocked, dict):
                names.extend(str(k) for k in blocked.keys())
            elif not any(k in parsed for k in ("error", "status")):
                for k, v in parsed.items():
                    if v is not None:
                        names.append(str(k))
    except ValueError:
        for line in text.splitlines():
            m = re.match(r"^\s*([@A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)?@[0-9][^\s]*)\s+\(", line)
            if m:
                names.append(m.group(1))
    return names


def _clear_ui_state(env_mod):
    """Remove persisted ui_deps_hash so a broken install is never cached as healthy."""
    if not env_mod.venv_exists():
        return
    state = env_mod.load_state()
    if UI_STATE_KEY in state:
        state.pop(UI_STATE_KEY, None)
        env_mod.save_state(state)


def _ui_deps_hash():
    return file_hash(
        [
            os.path.join(UI_DIR, "package-lock.json"),
            os.path.join(UI_DIR, "package.json"),
        ]
    )


def ensure_ui_deps(env=None, dry_run=False, force=False):
    """Install ui/node_modules without ever rewriting ui/package-lock.json.

    A plain `npm install` treats the lockfile as writable and re-derives it for
    the machine doing the install: on Windows it strips the `libc` fields off
    the Linux-only optional binaries (@next/swc-linux-*, rollup, lightningcss),
    on Linux it puts them back. Since the UI installs on every launch, everyone
    ends up with a modified lockfile they never asked for — which then blocks
    `manager update`, because a dirty tree aborts the pull.

    `--no-save` keeps the resolution but stops the write-back, and stays an
    incremental install (seconds) rather than the full wipe-and-refetch of
    `npm ci`. The lockfile is snapshotted and restored regardless, so this
    holds even if a future npm changes what `--no-save` covers.

    Gated on BOTH manifest hash AND runtime native-addon load probes so
    silently skipped npm 12 install scripts or missing Node addons are caught
    and repaired rather than recorded as ready.
    """
    from . import env as env_mod

    lock = os.path.join(UI_DIR, "package-lock.json")
    if not os.path.isfile(lock):
        warn("ui/package-lock.json is missing — skipping UI dependency install.")
        return False
    want = _ui_deps_hash()
    env = env or npm_env()
    state_matches = (
        not force
        and env_mod.venv_exists()
        and env_mod.load_state().get(UI_STATE_KEY) == want
        and os.path.isdir(os.path.join(UI_DIR, "node_modules"))
    )
    if state_matches:
        probe = probe_ui_deps(env=env)
        if probe["ok"]:
            ok("UI dependencies already installed.")
            return False
        warn(
            "UI dependencies hash matches, but native check failed (%s) — repairing..."
            % ", ".join(probe["failed"] or [probe.get("error") or "unknown"])
        )
    if dry_run:
        info("[dry-run] would run: npm install --no-save (in %s)" % UI_DIR)
        return False
    node_exe = find_node(env)
    npm = find_npm(env)
    if node_exe is None or npm is None:
        warn("UI dependency install skipped: %s." % describe_node_issue())
        return False

    info("Installing UI dependencies...")
    with open(lock, "rb") as f:
        before = f.read()
    code, _ = run(
        [npm, "install", "--no-save", "--no-audit", "--no-fund"],
        cwd=UI_DIR,
        env=env,
        stream=True,
        check=False,
    )
    with open(lock, "rb") as f:
        after = f.read()
    if after != before:
        with open(lock, "wb") as f:
            f.write(before)
        info("Reverted npm's edit to ui/package-lock.json (managed by the repo).")
    if code != 0:
        _clear_ui_state(env_mod)
        warn("UI dependency install failed — the UI may not start.")
        return False

    probe = probe_ui_deps(env=env)
    if not probe["ok"]:
        warn(
            "UI native dependency check failed (%s) — rebuilding native packages..."
            % ", ".join(probe["failed"] or [probe.get("error") or "unknown"])
        )
        run(
            [npm, "rebuild", *UI_NATIVE_REBUILD_PACKAGES, "--foreground-scripts"],
            cwd=UI_DIR,
            env=env,
            stream=True,
            check=False,
        )
        probe = probe_ui_deps(env=env)
        if not probe["ok"] and "prisma_client" in (probe.get("failed") or []):
            info("Generating Prisma client...")
            prisma_cli = os.path.join(
                UI_DIR, "node_modules", "prisma", "build", "index.js"
            )
            if os.path.isfile(prisma_cli):
                gen_cmd = [node_exe, prisma_cli, "generate"]
            else:
                gen_cmd = [npm, "exec", "--no", "--", "prisma", "generate"]
            run(gen_cmd, cwd=UI_DIR, env=env, stream=True, check=False)
            probe = probe_ui_deps(env=env)

    if not probe["ok"]:
        _clear_ui_state(env_mod)
        blocked = _blocked_install_scripts(npm, env)
        blocked_note = (
            " (npm install-scripts blocked: %s)" % ", ".join(blocked)
            if blocked
            else ""
        )
        warn(
            "UI dependency verification failed%s: %s — the UI may not start."
            % (blocked_note, probe.get("error") or "unknown error")
        )
        return False

    if env_mod.venv_exists():
        state = env_mod.load_state()
        state[UI_STATE_KEY] = want
        env_mod.save_state(state)
    ok("UI dependencies ready.")
    return True
