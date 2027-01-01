"""Bootstrap only the run.sh/run.bat project venv, then start the regular application."""

import hashlib
import importlib
import os
import runpy
import shutil
import subprocess
import sys
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile

RUNTIME = {
    "opencv-python-headless": "cv2",
    "numpy": "numpy",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "Pillow": "PIL.Image",
}


def fingerprint(requirements):
    versions = []
    for dist in RUNTIME:
        try:
            versions.append(metadata.version(dist))
        except metadata.PackageNotFoundError:
            versions.append(None)
    context = (sys.version, sys.platform, sys.implementation.cache_tag, versions)
    return hashlib.sha256(
        requirements.read_bytes() + repr(context).encode()
    ).hexdigest()


def prepare(root):
    venv = root / ".venv"
    if Path(sys.prefix).resolve() != venv.resolve() or sys.prefix == sys.base_prefix:
        raise RuntimeError(
            "Use run.sh or run.bat: dependency installation requires the project .venv."
        )
    requirements = root / "requirements.txt"
    marker = venv / "lab-ready-v2"
    try:
        cached = marker.read_bytes()
    except FileNotFoundError:
        cached = None
    stale = cached != fingerprint(requirements).encode()
    if stale:
        marker.unlink(missing_ok=True)
        # uv-created environments normally do not contain pip. Use the available
        # installer against this exact interpreter, never the system environment.
        args = ["-r", str(requirements)]
        if find_spec("pip") is not None:
            installer = [
                sys.executable,
                "-m",
                "pip",
                "--disable-pip-version-check",
                "install",
            ]
            offline_args = ["--no-index"]
            check_offline = (venv / "lab-ready-v1").is_file()
            installer_name = "pip"
        else:
            uv = shutil.which("uv")
            if uv is None:
                raise RuntimeError(
                    "No pip in .venv and uv was not found on PATH. "
                    "If using uv, make it available and run uv run app.py; "
                    "otherwise follow the manual installation instructions in README.md."
                )
            installer = [uv, "pip", "install", "--python", sys.executable]
            offline_args = ["--offline", "--no-index"]
            check_offline = True
            installer_name = "uv pip"
        # A legacy marker is not proof of installed dependencies. uv environments
        # may already be complete, so try an installed-only check first.
        offline_ok = (
            check_offline
            and subprocess.run(
                installer + offline_args + args,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
        if not offline_ok and subprocess.run(installer + args).returncode:
            raise RuntimeError(
                f"{installer_name} installation failed. Check the error above, "
                "or follow the offline installation instructions in README.md."
            )
    # Native wheels may have intact metadata but broken imports. Import once in
    # the application process, so healthy cached launches don't load cv2 twice.
    try:
        for module in RUNTIME.values():
            importlib.import_module(module)
    except (ImportError, OSError) as exc:
        marker.unlink(missing_ok=True)
        raise RuntimeError(
            f"Cannot import {module}: {exc}. Repair the project .venv "
            "using the manual installation instructions in README.md."
        ) from exc
    if stale:
        state = fingerprint(requirements).encode()
        with NamedTemporaryFile(dir=venv, delete=False) as tmp:
            tmp.write(state)
        try:
            os.replace(tmp.name, marker)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        (venv / "lab-ready-v1").unlink(missing_ok=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    try:
        prepare(root)
    except (OSError, RuntimeError) as exc:
        sys.exit(f"OpenCV Lab startup failed: {exc}")
    print("OpenCV Lab  http://127.0.0.1:8765/  (Ctrl+C to stop)", flush=True)
    runpy.run_path(str(root / "app.py"), run_name="__main__")
