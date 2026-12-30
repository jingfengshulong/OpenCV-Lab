"""图鉴的 API、输入限额、参数映射与逐像素复现。"""

import base64
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from time import sleep

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app
import gallery
from engine import run
from operators import MASK_KEYS, MEASURED, OPS
from runtime import png

client = TestClient(app.app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


def thumbnail(**body):
    return client.post("/api/gallery", json=body)


def raw(info):
    return base64.b64decode(info["url"].split(",")[1])


def params(key, **edits):
    return {**{p["key"]: p["default"] for p in OPS[key]["params"]}, **edits}


def test_all_cards():
    catalog = client.get("/api/init").json()["gallery"]
    ids = [key for group in catalog["groups"].values() for key in group]
    assert len(ids) == len(set(ids)) == 40
    assert set(catalog["cards"]) == set(OPS) | set(ids)
    for card, entry in catalog["cards"].items():
        res = thumbnail(card=card)
        assert res.status_code == 200, (card, res.text[:250])
        data = res.json()
        for k in ("input", "image"):
            assert max(data[k]["width"], data[k]["height"]) <= 384
            assert raw(data[k]).startswith(b"\x89PNG")
        assert bool(data["reference"]) == OPS[entry["op"]]["external"]
        if card in ids and entry["changes"]:
            src = gallery.small(app.samples[entry["source"]])
            expected = run(src, entry["op"], params(entry["op"], **entry["changes"]))
            assert png(gallery.small(expected)) == raw(data["image"])


@pytest.mark.parametrize("key", OPS)
def test_full_export(tmp_path, key):
    entry = gallery.CATALOG["cards"][key]
    assert entry["op"] == key and not entry["changes"]
    assert bool(entry["ref"]) == OPS[key]["external"]
    body = {
        "token": entry["source"],
        "template": entry["ref"],
        "focus": 0,
        "recipe": {
            "version": 1,
            "steps": [{"op": key, "enabled": True, "params": params(key)}],
        },
    }
    res = client.post("/api/render", json=body)
    assert res.status_code == 200, res.text[:200]
    data = res.json()
    assert not data["warning"] and data["stepCode"] == data["code"]
    (tmp_path / "图.png").write_bytes(png(app.samples[body["token"]]))
    (tmp_path / "实验.py").write_text(data["code"], encoding="utf-8")
    cmd = [
        sys.executable,
        "-I",
        "实验.py",
        "图.png",
        "结果.png",
        "--report",
        "指标.json",
    ]
    if body["template"]:
        (tmp_path / "参考.png").write_bytes(png(app.references[body["template"]][1]))
        cmd += ["--template", "参考.png"]
    if key in MASK_KEYS:
        cmd += ["--mask", "掩码.png"]
    subprocess.run(cmd, cwd=tmp_path, check=True, timeout=90)
    check_png(tmp_path / "结果.png", data["image"])
    assert (data["mask"] is not None) == (key in MASK_KEYS)
    if key in MASK_KEYS:
        check_png(tmp_path / "掩码.png", data["mask"])
    reports = json.loads((tmp_path / "指标.json").read_text(encoding="utf-8"))
    expected = {"1": data["details"][0]["report"]} if key in MEASURED else {}
    assert reports == expected
    if key == "phase_shift":
        report = reports["1"]
        assert abs(report["dx"] - 24) < 0.05 and abs(report["dy"]) < 0.05


def check_png(path, picture):
    """先比较编码，若编码不同则明确区分像素差异。"""
    actual, expected = path.read_bytes(), raw(picture)
    if actual == expected:
        return
    a, b = [
        cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_UNCHANGED)
        for blob in (actual, expected)
    ]
    assert a.shape == b.shape and a.dtype == b.dtype
    delta = cv2.absdiff(a, b)
    if np.any(delta):
        pixels = np.any(delta != 0, axis=2) if delta.ndim == 3 else delta != 0
        pytest.fail(
            f"{path.name} 有 {np.count_nonzero(pixels)} 个像素不同，最大通道差 {delta.max()}"
        )
    import warnings

    warnings.warn(f"{path.name} PNG 编码不同，解码后像素完全一致", stacklevel=2)


def test_inflight(monkeypatch):
    state = {"active": 0, "peak": 0}
    seen = []

    def observe(a, *args):
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        seen.append(a.shape)
        sleep(0.03)
        state["active"] -= 1
        return a

    monkeypatch.setattr(gallery, "run", observe)
    a = np.zeros((1024, 2048, 4), np.uint16)
    token = client.post("/api/upload", content=png(a)).json()["token"]

    def request(k):
        return thumbnail(card=k, source="current", token=token)

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(request, ["gaussian", "median", "canny", "sobel"]))
    assert all(
        r.status_code == 200 and r.json()["original"] == [2048, 1024] for r in results
    )
    assert state == {"active": 0, "peak": 1}
    assert seen == [(192, 384, 3)] * 4


@pytest.mark.parametrize(
    "body",
    [
        {"card": ["canny", "sobel"]},
        {"card": "canny", "source": "file:///x.png"},
        {"card": "missing"},
        {"card": "gaussian", "params": {"k": 61}},
        {"card": "phase_shift", "source": "current", "token": "atlas"},
        {
            "card": "phase_shift",
            "source": "current",
            "token": "sample",
            "template": "demo-shift",
        },
        {"card": "sobel", "source": "current", "token": "bad"},
    ],
)
def test_invalid_request(body):
    assert thumbnail(**body).status_code == 400


def test_isolation(monkeypatch):
    with monkeypatch.context() as m:

        def fail(*args):
            raise cv2.error("intentional")

        m.setattr(gallery, "run", fail)
        assert thumbnail(card="grayscale").status_code == 400
    assert thumbnail(card="grayscale").status_code == 200
    r = client.post(
        "/api/gallery",
        headers={"origin": "https://example.org"},
        json={"card": "sobel"},
    )
    assert r.status_code == 403
    token = client.post(
        "/api/upload", content=png(np.zeros((20, 4000), np.uint8))
    ).json()["token"]
    assert thumbnail(card="canny", source="current", token=token).status_code == 400


def test_science():
    a = np.random.default_rng(13).integers(0, 255, (77, 131, 3), dtype=np.uint8)
    assert np.array_equal(run(a, "mix_planes", params("mix_planes")), a[:, :, ::-1])
    assert np.array_equal(run(a, "wave_remap", params("wave_remap", amplitude=0)), a)
    assert run(a, "dct_map", params("dct_map")).shape == (78, 132)
    assert np.array_equal(run(a, "phase_shift", params("phase_shift"), a), a)
    blank = np.zeros((80, 100), np.uint8)
    assert not run(blank, "phase_only", params("phase_only")).any()
    with pytest.raises(ValueError, match="纯色"):
        run(blank, "phase_shift", params("phase_shift"), blank)
    with pytest.raises(ValueError, match="种子"):
        run(blank, "voronoi", params("voronoi"))
    blank[40, 50] = 255
    assert np.array_equal(
        run(blank, "hitmiss", params("hitmiss", pattern="孤立点", radius=0)), blank
    )
    colors = np.zeros((90, 90, 3), np.uint8)
    colors[:, :45, 1] = 255
    colors[:, 45:, 2] = 255
    projected = run(colors, "backproject", params("backproject", x=0, width=40))
    assert projected[:, :45].min() == 255 and projected[:, 45:].max() == 0
