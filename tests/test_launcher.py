import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import launcher

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "图像 Lab"
    venv = root / ".venv"
    venv.mkdir(parents=True)
    (root / "requirements.txt").write_bytes(b"numpy>=2")
    monkeypatch.setattr(sys, "prefix", str(venv))
    versions = dict.fromkeys(launcher.RUNTIME, "2")
    monkeypatch.setattr(launcher.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(launcher, "find_spec", lambda _: object())
    monkeypatch.setattr(launcher.importlib, "import_module", lambda _: None)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    return root, venv, versions, calls


def test_fresh_cached_and_changes(project, monkeypatch):
    root, venv, versions, calls = project
    req = root / "requirements.txt"
    launcher.prepare(root)
    marker = venv / "lab-ready-v2"
    first = marker.read_bytes()
    launcher.prepare(root)
    assert (
        len(calls) == 1 and calls[0][-1] == str(req) and calls[0][0] == sys.executable
    )
    req.write_bytes(b"numpy>=2.1")
    launcher.prepare(root)
    assert len(calls) == 2 and marker.read_bytes() != first
    versions["numpy"] = "2.5"
    launcher.prepare(root)
    assert len(calls) == 3
    monkeypatch.setattr(sys, "version", "different build")
    launcher.prepare(root)
    assert len(calls) == 4


def test_migrate_legacy_offline_and_pip_retry(project, monkeypatch):
    root, venv, _, calls = project
    legacy = venv / "lab-ready-v1"
    legacy.touch()
    launcher.prepare(root)
    assert len(calls) == 1 and "--no-index" in calls[0] and not legacy.exists()
    legacy.touch()
    marker = venv / "lab-ready-v2"
    marker.write_bytes(b"corrupt")
    calls.clear()

    def fail(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="pip installation failed"):
        launcher.prepare(root)
    assert legacy.exists() and not marker.exists()
    assert len(calls) == 2 and "--no-index" in calls[0] and "--no-index" not in calls[1]


def test_uv_venv_without_pip_checks_offline_and_caches(project, monkeypatch):
    root, venv, _, calls = project
    monkeypatch.setattr(launcher, "find_spec", lambda _: None)
    monkeypatch.setattr(launcher.shutil, "which", lambda _: "/mock path/uv")
    launcher.prepare(root)
    launcher.prepare(root)
    assert calls == [
        [
            "/mock path/uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "--offline",
            "--no-index",
            "-r",
            str(root / "requirements.txt"),
        ]
    ]
    assert (venv / "lab-ready-v2").is_file()


def test_uv_offline_failure_uses_normal_install(project, monkeypatch):
    root, venv, _, calls = project
    monkeypatch.setattr(launcher, "find_spec", lambda _: None)
    monkeypatch.setattr(launcher.shutil, "which", lambda _: "/mock/uv")

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1 if "--offline" in argv else 0)

    monkeypatch.setattr(subprocess, "run", run)
    launcher.prepare(root)
    assert len(calls) == 2 and "--no-index" in calls[0]
    assert "--offline" not in calls[1] and "--no-index" not in calls[1]
    assert calls[1][:5] == ["/mock/uv", "pip", "install", "--python", sys.executable]
    assert (venv / "lab-ready-v2").is_file()


def test_uv_failure_does_not_write_ready_marker(project, monkeypatch):
    root, venv, _, calls = project
    monkeypatch.setattr(launcher, "find_spec", lambda _: None)
    monkeypatch.setattr(launcher.shutil, "which", lambda _: "/mock/uv")

    def fail(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="uv pip installation failed"):
        launcher.prepare(root)
    assert len(calls) == 2 and not (venv / "lab-ready-v2").exists()


def test_missing_pip_and_uv_has_actionable_error(project, monkeypatch):
    root, venv, _, calls = project
    monkeypatch.setattr(launcher, "find_spec", lambda _: None)
    monkeypatch.setattr(launcher.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="uv run app.py"):
        launcher.prepare(root)
    assert not calls and not (venv / "lab-ready-v2").exists()


def test_native_import_failure_invalidates_cache_without_pip(project, monkeypatch):
    root, venv, _, calls = project
    launcher.prepare(root)

    def broken(module):
        raise ImportError("missing native library")

    monkeypatch.setattr(launcher.importlib, "import_module", broken)
    with pytest.raises(RuntimeError, match="Cannot import cv2"):
        launcher.prepare(root)
    assert len(calls) == 1 and not (venv / "lab-ready-v2").exists()


def test_never_install_outside_project_venv(project, monkeypatch):
    root, _, _, calls = project
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    with pytest.raises(RuntimeError, match="requires the project .venv"):
        launcher.prepare(root)
    assert not calls


def test_runtime_imports_cover_current_requirements():
    names = {
        re.split("[<>=!~ ]", line)[0]
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if line and not line.startswith("#")
    }
    assert names == set(launcher.RUNTIME)


@pytest.mark.skipif(os.name != "posix", reason="POSIX shell fixture")
def test_real_shell_entry_in_unicode_path(tmp_path):
    root = tmp_path / "本地 空间"
    root.mkdir()
    for filename in ("run.sh", "launcher.py"):
        shutil.copyfile(ROOT / filename, root / filename)
    (root / "requirements.txt").write_bytes(b"")
    (root / "app.py").write_text('print("APP STARTED")')
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(root / ".venv")], check=True
    )
    # Local stand-ins: exercise the real shell, venv interpreter and child process.
    # No package index, wheels, native libraries, or application server are required.
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    for module in ("cv2", "numpy", "fastapi", "uvicorn"):
        (stubs / f"{module}.py").touch()
    (stubs / "PIL").mkdir()
    (stubs / "PIL" / "__init__.py").touch()
    (stubs / "PIL" / "Image.py").touch()
    pip = stubs / "pip.py"
    pip.write_text(
        "from pathlib import Path\np=Path('pip-calls'); p.write_text(p.read_text()+'x' if p.exists() else 'x')"
    )
    env = {**os.environ, "PYTHONPATH": str(stubs), "PIP_NO_INDEX": "1"}
    argv = ["sh", str(root / "run.sh")]
    for _ in range(2):
        result = subprocess.run(
            argv, cwd=tmp_path, env=env, capture_output=True, text=True, check=True
        )
        assert "APP STARTED" in result.stdout
    assert (root / "pip-calls").read_text() == "x"
    (root / "requirements.txt").write_bytes(b"# changed")
    pip.write_text("raise SystemExit(23)")
    failed = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert failed.returncode and "pip installation failed" in failed.stderr
    assert (
        "APP STARTED" not in failed.stdout
        and not (root / ".venv" / "lab-ready-v2").exists()
    )
