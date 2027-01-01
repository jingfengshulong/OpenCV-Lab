"""Replays from real packets should be retryable after a local output path error."""

import io
import json
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app
from operators import OPS
from runtime import png


@pytest.fixture
def packet_replay(tmp_path):
    client = TestClient(app, base_url="http://127.0.0.1", headers={"X-Lab": "1"})
    data = png(np.arange(120, dtype=np.uint8).reshape(10, 12))
    token = client.post("/api/upload", content=data).json()["token"]
    params = {p["key"]: p["default"] for p in OPS["paint_mask"]["params"]}
    recipe = {
        "version": 1,
        "steps": [{"op": "paint_mask", "enabled": True, "params": params}],
    }
    reply = client.post("/api/experiment", json={"token": token, "recipe": recipe})
    assert reply.status_code == 200
    with ZipFile(io.BytesIO(reply.content)) as z:
        for name in ("lab.py", "input.png"):
            (tmp_path / name).write_bytes(z.read(name))
        expected = {
            name: z.read(name) for name in ("result.png", "report.json", "mask.png")
        }

    def replay(result="out.png", mask="mask.png"):
        return subprocess.run(
            [
                sys.executable,
                "lab.py",
                "input.png",
                result,
                "--report",
                "report.json",
                "--mask",
                mask,
            ],
            cwd=tmp_path,
            capture_output=True,
        )

    return replay, expected


@pytest.mark.parametrize("missing", ["result", "mask"])
def test_failed_replay_leaves_no_partial_companions_then_same_names_retry(
    packet_replay, tmp_path, missing
):
    replay, expected = packet_replay
    if missing == "result":
        attempt = replay(result="missing/result.png")
    else:
        (tmp_path / "out.png").write_bytes(b"previous result")
        attempt = replay(mask="missing/mask.png")
        assert (tmp_path / "out.png").read_bytes() == b"previous result"
    assert attempt.returncode == 2
    assert not (tmp_path / "report.json").exists()
    assert not (tmp_path / "mask.png").exists()
    assert not list(tmp_path.glob(".opencv-lab-*.tmp"))
    ok = replay()
    assert ok.returncode == 0, ok.stderr
    assert (tmp_path / "out.png").read_bytes() == expected["result.png"]
    assert (tmp_path / "mask.png").read_bytes() == expected["mask.png"]
    assert json.loads((tmp_path / "report.json").read_bytes()) == json.loads(
        expected["report.json"]
    )


def test_refused_report_keeps_existing_files(packet_replay, tmp_path):
    replay, _ = packet_replay
    originals = {"out.png": b"previous result", "report.json": b"existing report"}
    for name, data in originals.items():
        (tmp_path / name).write_bytes(data)
    assert replay().returncode == 2
    for name, data in originals.items():
        assert (tmp_path / name).read_bytes() == data
    assert not (tmp_path / "mask.png").exists()
    assert not list(tmp_path.glob(".opencv-lab-*.tmp"))


def test_late_replace_failure_rolls_back_only_this_run(tmp_path, monkeypatch):
    import os

    from engine import write_replay_outputs

    out = tmp_path / "out.png"
    out.write_bytes(b"old result")
    report, mask = tmp_path / "report.json", tmp_path / "mask.png"

    def unavailable(temp, dest):
        assert dest == out and temp.read_bytes() == b"new result"
        assert report.read_bytes() == b"report" and mask.read_bytes() == b"mask"
        raise PermissionError("result file is busy")

    monkeypatch.setattr(os, "replace", unavailable)
    with pytest.raises(PermissionError):
        write_replay_outputs(out, b"new result", [(report, b"report"), (mask, b"mask")])
    assert out.read_bytes() == b"old result"
    assert set(tmp_path.iterdir()) == {out}
