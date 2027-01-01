import base64
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app, sample
from engine import pipeline, run, script, validate_recipe
from operators import OPS
from reference_cache import ReferenceCache
from runtime import decode, png, roi

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


def step(key, **changes):
    params = {p["key"]: p["default"] for p in OPS[key]["params"]}
    return {"op": key, "enabled": True, "params": {**params, **changes}}


def render(steps, **options):
    return client.post(
        "/api/render",
        json={"token": "sample", "recipe": {"version": 1, "steps": steps}, **options},
    )


@pytest.mark.parametrize(
    "w,h", [(2, 1), (997, 341), (3072, 1325), (4096, 1024), (503, 383)]
)
def test_drag_to_roi(w, h):
    rng = np.random.default_rng(65)
    a = rng.integers(256, size=(h, w), dtype=np.uint8)
    for _ in range(40):
        x, y = rng.integers(w), rng.integers(h)
        u, v = rng.integers(x + 1, w + 1), rng.integers(y + 1, h + 1)
        x0, y0, x1, y1 = [
            int(np.ceil(start * 1e6 / side))
            for start, side in [(x, w), (y, h), (u, w), (v, h)]
        ]
        args = [n / 10000 for n in (x0, y0, x1 - x0, y1 - y0)]
        assert roi(a, *args) == (x, y, u, v)
        assert np.array_equal(
            run(a, "crop", dict(zip(("x", "y", "width", "height"), args))), a[y:v, x:u]
        )


@pytest.mark.parametrize("view", ["最佳位置", "相关热图"])
def test_external_full(tmp_path, view):
    patch = sample[130:220, 630:721]
    data = client.post("/api/template", content=png(patch)).json()
    steps = [step("external_match", view=view)]
    r = render(steps, template=data["token"])
    assert r.status_code == 200
    body = r.json()
    output = base64.b64decode(body["image"]["url"].split(",")[1])
    assert (
        "--template template.png" in body["code"] and data["token"] not in body["code"]
    )
    (tmp_path / "实验.py").write_text(body["code"], encoding="utf-8")
    (tmp_path / "原图.png").write_bytes(png(sample))
    (tmp_path / "模板.png").write_bytes(png(patch))
    cmd = [sys.executable, "实验.py", "原图.png", "输出.png"]
    p = subprocess.run(cmd, cwd=tmp_path, capture_output=True)
    assert p.returncode and b"--template" in p.stderr
    subprocess.run(cmd + ["--template", "模板.png"], cwd=tmp_path, check=True)
    assert output == (tmp_path / "输出.png").read_bytes()
    if view == "相关热图":
        assert decode(output)[0].shape == (711, 910, 3)
    else:
        assert decode(output)[0][130, 630].tolist() == [36, 27, 255]


def test_external_reference():
    spec = step("external_match")
    assert "重新导入" in render([spec]).json()["error"]
    assert render([spec], template={"path": "../bad.png"}).status_code == 400
    assert render([step("external_match", ref="file:///bad.png")]).status_code == 400
    spec["enabled"] = False
    out, _, _ = pipeline(sample, [spec])
    assert np.array_equal(sample, out)
    assert "NEED_TEMPLATE = False" in script([spec])
    assert render([spec]).status_code == 200


def test_cache_separation():
    a = png(sample[:44, :55])
    token = client.post("/api/upload", content=a).json()["token"]
    ids = [
        client.post("/api/template", content=a).json()["token"]
        for _ in range(ReferenceCache.max_items)
    ]
    # A recall promotes the oldest reference; the second is evicted instead.
    assert client.post(
        "/api/recall", json={"kind": "template", "token": ids[0]}
    ).is_success
    ids.append(client.post("/api/template", content=a).json()["token"])
    assert client.post(
        "/api/recall", json={"kind": "template", "token": ids[0]}
    ).is_success
    assert client.post("/api/recall", json={"token": ids[0]}).status_code == 404
    assert client.post("/api/recall", json={"token": token}).status_code == 200
    for val in [ids[1], token, None, {}, [".."]]:
        assert (
            client.post(
                "/api/recall", json={"kind": "template", "token": val}
            ).status_code
            == 404
        )
    assert (
        client.post(
            "/api/recall", json={"kind": "template", "token": ids[-1]}
        ).status_code
        == 200
    )


@pytest.mark.parametrize(
    "patch",
    [
        np.zeros((5, 10), np.uint8),
        np.zeros((801, 1), np.uint8),
        np.zeros((2, 1001), np.uint8),
    ],
)
def test_invalid_template(patch):
    with pytest.raises(ValueError):
        pipeline(sample, [step("external_match")], template_image=patch)


@pytest.mark.parametrize(
    "op,kwargs",
    [
        ("circles", {"min_r": 200, "max_r": 150}),
        ("region_filter", {"min_ratio": 2, "max_ratio": 1}),
        ("grabcut", {"x": 0, "y": 0, "width": 100, "height": 100}),
        ("grabcut", {"width": 0.0001, "height": 0.0001}),
        ("crop", {"width": 0.00001}),
        ("template", {"width": 100, "x": 20}),
        ("perspective", {"x2": 12, "y2": 8}),
    ],
)
def test_validation(op, kwargs):
    res = render([step(op, **kwargs)])
    assert res.status_code == 400
    assert "第 1 步" in res.json()["error"]


@pytest.mark.parametrize(
    "key", ["nlmeans", "circles", "grabcut", "polygons", "region_filter"]
)
def test_resource_guard(key):
    with pytest.raises(ValueError, match="万像素"):
        pipeline(np.zeros((1400, 1200), np.uint8), [step(key)])


def test_filter_criteria():
    src = np.zeros((100, 100), np.uint8)
    src[20:40, 35:55] = 255
    src[0:10, 10:25] = 255
    src[50:90, 60:74] = 255
    spec = step("region_filter", min_ratio=0.8, edge="去除", mode="最大一个")
    mask = pipeline(src, [spec])[0]
    assert cv2.countNonZero(mask) == 400
    assert mask[20, 35] == 255


def test_fourier_constant():
    g = np.full((65, 70), 138, np.uint8)
    low = pipeline(g, [step("frequency", mode="低通")])[0]
    high = pipeline(g, [step("frequency", mode="高通")])[0]
    assert np.array_equal(low, g) and not high.any()


def test_hough_finds_sample_sun():
    out = pipeline(sample, [step("circles")])[0]
    region = out[295:315, 326:346]
    assert np.any(np.all(region == [30, 35, 255], axis=-1))


def test_old_recipes():
    import json

    for name in ["shape", "rectify", "red"]:
        path = Path(__file__).parents[1] / "recipes" / (name + ".json")
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert validate_recipe(raw) == raw["steps"]


@pytest.mark.parametrize("h,w", [(63, 79), (64, 80)])
def test_frequency_picker_full_recipe_probe_uses_step_input(h, w):
    """A probe in slot 16 must see slot 15's output on its unpadded grid."""
    y, x = np.indices((h, w))
    src = np.rint(140 + 70 * np.cos(2 * np.pi * (9 * x / w + 4 * y / h))).astype(
        np.uint8
    )
    token = client.post("/api/upload", content=png(src)).json()["token"]
    prefix = [dict(step("invert"), enabled=False) for _ in range(14)]
    probe = step("spectrum", dc="去除", window="无")
    r = render([*prefix, step("flip", direction="左右"), probe], token=token)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["details"]) == 16 and not body["warning"]
    spectrum = decode(base64.b64decode(body["image"]["url"].split(",")[1]))[0]
    assert spectrum.shape == (h, w)
    # Independent exact spatial input and NumPy reference for bright-peak positions.
    expected = np.abs(
        np.fft.fftshift(np.fft.fft2(np.fliplr(src.astype(float)) - src.mean()))
    )
    assert set(map(tuple, np.argwhere(spectrum >= 253))) == set(
        map(tuple, np.argwhere(expected > expected.max() * 0.99))
    )
