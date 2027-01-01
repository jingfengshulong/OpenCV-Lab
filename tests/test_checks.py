import sys
from types import SimpleNamespace

from tools import catalog, checks


def test_catalog_check_does_not_rewrite(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "ROOT", tmp_path)
    doc = tmp_path / "OPERATORS.md"
    assert catalog.main(["--check"]) == 1 and not doc.exists()
    doc.write_bytes(b"locally edited\r\n")
    assert catalog.main(["--check"]) == 1
    assert doc.read_bytes() == b"locally edited\r\n"
    assert catalog.main([]) == 0
    assert catalog.main(["--check"]) == 0


def test_optional_skips_and_full_python_command(monkeypatch, capsys):
    monkeypatch.setattr(checks.shutil, "which", lambda _: None)
    monkeypatch.setattr(checks, "find_spec", lambda _: None)
    calls = []

    def run(argv, *, cwd, check):
        assert cwd == checks.ROOT and not check
        calls.append(argv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(checks.subprocess, "run", run)
    assert checks.main([]) == 0
    assert calls == [
        [sys.executable, "-m", "tools.catalog", "--check"],
        [sys.executable, "-m", "tools.check_docs"],
        [sys.executable, "-m", "pytest", "-q"],
    ]
    output = capsys.readouterr().out
    assert output.count("SKIP") == 3
    assert "node not on PATH" in output and "ruff not installed" in output


def test_failure_still_runs_remaining_checks(monkeypatch, capsys):
    monkeypatch.setattr(checks.shutil, "which", lambda name: name)
    monkeypatch.setattr(checks, "find_spec", lambda _: True)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if "pytest" in argv:
            raise OSError("cannot start pytest")
        return SimpleNamespace(returncode=7 if argv[0] == "node" else 0)

    monkeypatch.setattr(checks.subprocess, "run", run)
    assert checks.main(["--quick"]) == 1
    assert calls[1] == [sys.executable, "-m", "tools.check_docs"]
    assert "tests/test_registry.py::test_registry" in calls[2]
    assert "tests/test_check_docs.py" in calls[2]
    assert calls[3][1] == "--test" and all(s.endswith(".test.js") for s in calls[3][2:])
    assert calls[-1] == [sys.executable, "-m", "ruff", "format", "--check", "."]
    output = capsys.readouterr().out
    assert output.count("FAIL") == 2 and "exit 7" in output
    assert "cannot start pytest" in output


def test_docs_failure_still_executes_other_steps(monkeypatch, capsys):
    monkeypatch.setattr(checks.shutil, "which", lambda _: None)
    monkeypatch.setattr(checks, "find_spec", lambda _: None)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=int("tools.check_docs" in argv))

    monkeypatch.setattr(checks.subprocess, "run", run)
    assert checks.main(["--quick"]) == 1
    assert any("pytest" in call for call in calls)
    assert "local documentation links: exit 1" in capsys.readouterr().out
