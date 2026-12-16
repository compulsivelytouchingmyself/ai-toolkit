"""Host-library checks needed by Python packages with native extensions.

The manager itself stays stdlib-only, but OpenCV's Linux wheel dynamically
loads libGL even for training jobs that never open a window. Minimal cloud
images commonly omit it, causing every job type to fail while importing cv2.
"""

import ctypes
import os
import shutil
import subprocess

from .util import IS_LINUX, clean_env, info, venv_python, warn


_PACKAGES = {
    "apt-get": ["libgl1", "libglib2.0-0"],
    "dnf": ["mesa-libGL", "glib2"],
    "yum": ["mesa-libGL", "glib2"],
    "apk": ["mesa-gl", "glib"],
}


def _libgl_available():
    if not IS_LINUX:
        return True, "not required on this platform"
    try:
        ctypes.CDLL("libGL.so.1")
        return True, "libGL.so.1 available"
    except OSError as e:
        return False, str(e)


def _opencv_import_status():
    python = venv_python()
    if not os.path.isfile(python):
        return None, "Python environment not created yet"
    try:
        proc = subprocess.run(
            [python, "-c", "import cv2; print(cv2.__version__)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            env=clean_env(),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    if proc.returncode == 0:
        version = proc.stdout.decode("utf-8", errors="replace").strip()
        return True, "cv2 %s" % (version or "imported")
    error = proc.stderr.decode("utf-8", errors="replace").strip()
    useful = next(
        (line.strip() for line in reversed(error.splitlines()) if line.strip()),
        "cv2 import failed",
    )
    return False, useful


def image_runtime_status():
    """Return (ok, detail) for the host libraries required by cv2."""
    if not IS_LINUX:
        return True, "not required on this platform"
    lib_ok, lib_detail = _libgl_available()
    if not lib_ok:
        return False, lib_detail
    cv_ok, cv_detail = _opencv_import_status()
    if cv_ok is None:
        return True, lib_detail
    return cv_ok, cv_detail


def _package_manager():
    for name in ("apt-get", "dnf", "yum", "apk"):
        path = shutil.which(name)
        if path:
            return name, path
    return None, None


def _privilege_prefix():
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return []
    sudo = shutil.which("sudo")
    if not sudo:
        return None
    try:
        probe = subprocess.run(
            [sudo, "-n", "true"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return [sudo, "-n"] if probe.returncode == 0 else None


def repair_command():
    manager, _ = _package_manager()
    packages = _PACKAGES.get(manager)
    if not manager or not packages:
        return "install the package providing libGL.so.1 for this Linux distribution"
    prefix = "" if (hasattr(os, "geteuid") and os.geteuid() == 0) else "sudo "
    if manager == "apt-get":
        return "%sapt-get update && %sapt-get install -y %s" % (
            prefix,
            prefix,
            " ".join(packages),
        )
    return "%s%s install -y %s" % (prefix, manager, " ".join(packages))


def ensure_image_runtime(dry_run=False):
    """Best-effort installation of libGL for minimal Linux cloud images."""
    if not IS_LINUX:
        return True
    ok, detail = image_runtime_status()
    if ok:
        return True

    manager, executable = _package_manager()
    privilege = _privilege_prefix()
    packages = _PACKAGES.get(manager)
    if not executable or not packages or privilege is None:
        warn(
            "OpenCV system runtime is missing (%s). Run: %s"
            % (detail, repair_command())
        )
        return False

    commands = []
    if manager == "apt-get":
        commands.append(privilege + [executable, "update"])
    commands.append(privilege + [executable, "install", "-y"] + packages)
    if dry_run:
        for command in commands:
            info("[dry-run] would run %s" % " ".join(command))
        return True

    info("Installing OpenCV Linux runtime libraries (%s)..." % ", ".join(packages))
    for command in commands:
        try:
            proc = subprocess.run(command, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as e:
            warn(
                "Could not install OpenCV system runtime: %s. Run: %s"
                % (e, repair_command())
            )
            return False
        if proc.returncode != 0:
            warn("Could not install OpenCV system runtime. Run: %s" % repair_command())
            return False

    ok, detail = image_runtime_status()
    if ok:
        info("OpenCV Linux runtime is available (%s)." % detail)
        return True
    warn("OpenCV still cannot load after system package installation (%s)." % detail)
    return False
