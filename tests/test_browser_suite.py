from contextlib import contextmanager
from unittest.mock import Mock

import psutil
import pytest

from tools import browser_suite as suite


@pytest.mark.parametrize(
    ("result", "expected", "calls"),
    [
        (0, 0, 2),
        (5, 1, 1),
        (psutil.TimeoutExpired(3), 1, 1),
        (KeyboardInterrupt(), 130, 1),
    ],
)
def test_run_and_cleanup(monkeypatch, result, expected, calls):
    finished, seen = [], []
    monkeypatch.setenv("LAB_URL", "http://example.invalid")
    monkeypatch.setattr(suite, "browser_path", lambda: "/fake/chromium")

    @contextmanager
    def local():
        try:
            yield "http://127.0.0.1:43210"
        finally:
            finished.append(True)

    def run(script, timeout, env):
        assert env["LAB_URL"] == "http://127.0.0.1:43210"
        assert env["CHROMIUM_PATH"] == "/fake/chromium" and timeout > 0
        seen.append(script)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(suite, "local_server", local)
    monkeypatch.setattr(suite, "run_check", run)
    assert suite.main([]) == expected and finished == [True]
    assert seen == [suite.CHECKS[name][0] for name in suite.DEFAULT][:calls]


def test_server_cleanup_on_failed_start(monkeypatch):
    server = Mock()
    ctx = Mock()
    ctx.Process.return_value = server
    monkeypatch.setattr(suite.mp, "get_context", lambda _: ctx)
    server.is_alive.side_effect = [True, False]

    def fail(process, port):
        assert process is server and 0 < port <= 65535
        raise RuntimeError("startup timed out")

    monkeypatch.setattr(suite, "wait_ready", fail)
    with pytest.raises(RuntimeError, match="startup timed out"), suite.local_server():
        pytest.fail("not ready")
    server.terminate.assert_called_once()
    server.join.assert_called_once()
    server.close.assert_called_once()


def test_owned_browser_tree_on_timeout(monkeypatch):
    proc, child = Mock(), Mock()
    proc.wait.side_effect = psutil.TimeoutExpired(1)
    proc.children.return_value = [child]
    monkeypatch.setattr(psutil, "Popen", lambda *a, **k: proc)
    wait = Mock(side_effect=[([proc], [child]), ([child], [])])
    monkeypatch.setattr(psutil, "wait_procs", wait)
    with pytest.raises(psutil.TimeoutExpired):
        suite.run_check("packet_restore_check.py", 1, {})
    proc.terminate.assert_called_once()
    child.terminate.assert_called_once()
    child.kill.assert_called_once()
    proc.kill.assert_not_called()


def test_missing_browser_and_unknown_check(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CHROMIUM_PATH", str(tmp_path / "missing"))
    monkeypatch.setattr(
        suite, "local_server", lambda: pytest.fail("unexpected startup")
    )
    assert suite.main(["restore"]) != 0
    assert "CHROMIUM_PATH" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        suite.main(["http://other.test"])
    assert exc.value.code == 2
