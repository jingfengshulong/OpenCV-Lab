import base64
import io
import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

import experiment
from app import app
from operators import OPS
from runtime import png

client = TestClient(app, base_url="http://127.0.0.1", headers={"X-Lab": "1"})
standard = {
    "input.png",
    "result.png",
    "report.json",
    "recipe.json",
    "lab.py",
    "README.txt",
    "requirements.txt",
}


def step(op, enabled=True):
    return {
        "op": op,
        "enabled": enabled,
        "params": {s["key"]: s["default"] for s in OPS[op]["params"]},
    }


def payload(*steps, **overrides):
    return {
        "token": "sample",
        "recipe": {"version": 1, "steps": list(steps)},
        **overrides,
    }


def packet(**body):
    return client.post("/api/experiment", json=body)


def test_replay_includes_mask_reference_and_normalised_inputs(tmp_path):
    # 16-bit BGRA source reproduces the lab's 8-bit BGR input (no EXIF/alpha).
    frame = np.random.default_rng(41).integers(0, 65536, (56, 72, 4), dtype=np.uint16)
    ref = np.arange(56 * 72, dtype=np.uint8).reshape(56, 72)
    a = client.post("/api/upload", content=png(frame)).json()
    b = client.post("/api/template", content=png(ref)).json()
    body = payload(
        step("pair_blend"),
        step("paint_mask"),
        step("invert"),
        token=a["token"],
        template=b["token"],
    )
    preview = client.post("/api/render", json={**body, "focus": 1}).json()
    r = packet(**body)
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        assert set(z.namelist()) == standard | {"template.png", "mask.png"}
        assert z.read("input.png") == png(
            np.rint(frame[:, :, :3] / np.float32(257)).astype(np.uint8)
        )
        assert z.read("template.png") == png(ref)
        assert json.loads(z.read("recipe.json")) == body["recipe"]
        assert z.read("lab.py").decode() == preview["code"]
        for key, name in [("image", "result.png"), ("mask", "mask.png")]:
            assert z.read(name) == base64.b64decode(preview[key]["url"].split(",")[1])
        assert json.loads(z.read("report.json")) == {
            "2": preview["details"][1]["report"]
        }
        z.extractall(tmp_path)
    subprocess.run(
        [
            sys.executable,
            "lab.py",
            "input.png",
            "out.png",
            "--template",
            "template.png",
            "--report",
            "out.json",
            "--mask",
            "out-mask.png",
        ],
        cwd=tmp_path,
        check=True,
    )
    assert (tmp_path / "out.png").read_bytes() == (tmp_path / "result.png").read_bytes()
    assert (tmp_path / "out-mask.png").read_bytes() == (
        tmp_path / "mask.png"
    ).read_bytes()
    assert json.loads(
        (tmp_path / "out.json").read_text(encoding="utf-8")
    ) == json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))


def test_unneeded_reference_and_disabled_steps():
    body = payload(step("pair_blend", False), template="atlas")
    with zipfile.ZipFile(io.BytesIO(packet(**body).content)) as z:
        assert set(z.namelist()) == standard
        assert z.read("input.png") == z.read("result.png")
        assert json.loads(z.read("report.json")) == {}
        assert not json.loads(z.read("recipe.json"))["steps"][0]["enabled"]


@pytest.mark.parametrize(
    "body,code",
    [
        (payload(token="expired"), 404),
        (payload(token=[]), 404),
        (payload(step("pair_blend"), template="expired"), 400),
        (payload(step("pair_blend"), template=[]), 400),
        (payload(step("invert"), recipe={"version": 2, "steps": []}), 400),
        (
            payload(
                step("invert"),
                {
                    **step("crop"),
                    "params": {"x": 90, "y": 0, "width": 90, "height": 10},
                },
            ),
            400,
        ),
    ],
)
def test_failure_is_not_a_partial_packet(body, code):
    reply = packet(**body)
    assert reply.status_code == code and reply.json()["error"]


@pytest.mark.parametrize("limit", ["MAX_BYTES", "MAX_ZIP_BYTES"])
def test_replay_and_zip_bound(monkeypatch, limit):
    monkeypatch.setattr(experiment, limit, 5000)
    reply = packet(**payload())
    assert reply.status_code == 400 and reply.json()["error"]
