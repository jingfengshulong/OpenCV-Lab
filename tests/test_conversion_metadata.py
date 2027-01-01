"""Descriptions in the actual step panel match the processed PNG channel layout."""

import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app
from engine import pipeline, run
from operators import OPS
from runtime import png

client = TestClient(app.app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})

GRAY_TERMINALS = {
    "hog_cells": "灰度方向图",
    "hog_compare": "灰度绝对差",
    "lbp_compare": "二值编码不一致图",
    "ssim_map": "灰度局部 SSIM 图",
}


def step(key, enabled=True, **changes):
    return dict(
        op=key,
        enabled=enabled,
        params={p["key"]: p["default"] for p in OPS[key]["params"]} | changes,
    )


def upload(a, reference=False):
    r = client.post("/api/template" if reference else "/api/upload", content=png(a))
    assert r.status_code == 200, r.text
    return r.json()["token"]


def pixels(data):
    return cv2.imdecode(
        np.frombuffer(base64.b64decode(data["image"]["url"].split(",")[1]), np.uint8),
        cv2.IMREAD_UNCHANGED,
    )


@pytest.mark.parametrize("key,note", GRAY_TERMINALS.items())
@pytest.mark.parametrize("color", [False, True])
def test_actual_gray_pair_terminal_api(key, note, color):
    y, x = np.indices((37, 61))
    a = np.uint8(x * 3 + y % 13)
    b = np.uint8(y * 4 + x % 17)
    if color:
        a = np.stack([a, a // 2, 255 - a], axis=-1)
        b = np.stack([b, b // 2, 255 - b], axis=-1)
    src = upload(a)
    ref = upload(b, True) if OPS[key]["external"] else None
    s = step(key)
    response = client.post(
        "/api/render",
        json=dict(token=src, template=ref, focus=0, recipe=dict(version=1, steps=[s])),
    )
    assert response.status_code == 200, response.text[:300]
    data = response.json()
    assert data["warning"] is None
    d = data["details"][0]
    assert d["input"]["channels"] == (3 if color else 1)
    assert d["channels"] == data["frame"]["channels"] == 1
    assert note in d["conversion"] and "BGR 标记图" not in d["conversion"]
    direct_report = {}
    expected = run(a, key, s["params"], b, report=direct_report)
    assert expected.ndim == 2
    np.testing.assert_array_equal(pixels(data), expected)
    assert d["report"] == direct_report and data["code"] == data["stepCode"]


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("mode", ["灰度", "保留色度"])
def test_histogram_match_actual_conversion_modes(color, mode):
    a = np.arange(35, dtype=np.uint8).reshape(5, 7)
    ref = np.full((7, 9, 3), [20, 30, 80], np.uint8)
    if color:
        a = np.stack([a, 255 - a, a // 2], axis=-1)
    target = step("histogram_match", mode=mode)
    out, details, warning = pipeline(a, [target], template_image=ref)
    d = details[0]
    assert warning is None
    expected_channels = 3 if color and mode == "保留色度" else 1
    assert d["channels"] == expected_channels
    if expected_channels == 3:
        assert "YCrCb" in d["conversion"] and "转回 BGR" in d["conversion"]
    else:
        assert "输出灰度" in d["conversion"]
    report = {}
    np.testing.assert_array_equal(
        out, run(a, target["op"], target["params"], ref, report=report)
    )
    assert report == d["report"]


def test_tiny_disabled_and_failed_pair_preview_metadata():
    # Valid 1x1 SSIM (grayscale output) and reference geometry errors do not
    # masquerade as a successful selected-step report.
    a, b = np.uint8([[30]]), np.uint8([[40]])
    s = step("ssim_map")
    out, details, warning = pipeline(a, [s], template_image=b)
    assert warning is None and out.shape == (1, 1)
    assert details[0]["channels"] == 1 and "灰度局部 SSIM" in details[0]["conversion"]
    _, details, _ = pipeline(a, [step("ssim_map", False)], template_image=None)
    assert details[0]["conversion"] == "已禁用，输入原样传递"
    _, details, warning = pipeline(
        a, [step("invert"), s], preview=0, template_image=None
    )
    assert warning and "参考图" in warning and len(details) == 1
    assert "SSIM" not in details[0]["conversion"]
    with pytest.raises(ValueError, match="尺寸不同"):
        pipeline(a, [s], template_image=np.zeros((1, 2), np.uint8))


def test_other_terminal_bgr_metadata_stays_true():
    rng = np.random.default_rng(33)
    a = rng.integers(0, 256, (90, 81), dtype=np.uint8)
    out, details, warning = pipeline(a, [step("sift")])
    assert warning is None and out.shape == (90, 81, 3)
    assert details[0]["channels"] == 3 and "BGR 标记图" in details[0]["conversion"]
