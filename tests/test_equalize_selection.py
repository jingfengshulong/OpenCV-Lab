"""只在最终掩码内计算直方图，并精确保留外部像素。"""

import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app, samples
from engine import pipeline, script
from operators import OPS
from runtime import png

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


def selection(key="mask_logic", **edits):
    params = {p["key"]: p["default"] for p in OPS[key]["params"]}
    if key == "mask_logic":
        params.update(marks=[], combine="仅参考")
    params.update(output="选区均衡", **edits)
    return dict(op=key, enabled=True, params=params)


def test_known_histogram_excludes_background_and_holes():
    image = np.uint8([[10, 40, 252, 80], [117, 80, 120, 0]])
    ref = np.uint8([[127, 128, 0, 255], [10, 254, 255, 127]])
    expected = np.uint8([[10, 0, 252, 170], [117, 170, 255, 0]])
    data = {}
    out, details, _ = pipeline(
        image, [selection()], template_image=ref, capture=data, focus=0
    )
    assert np.array_equal(out, expected)
    assert np.array_equal(data["mask"], (ref > 127).astype(np.uint8) * 255)
    stats = details[0]["report"]
    assert stats["mean"] == [80.0] and stats["mask_pixels"] == 4
    assert stats["equalization"] == dict(
        plane="灰度", before=[40, 120], after=[0, 255], changed=4
    )
    image[ref <= 127] = 255
    updated = pipeline(image, [selection()], template_image=ref)[0]
    assert np.array_equal(updated[ref > 127], expected[ref > 127])
    assert (updated[ref <= 127] == 255).all()


@pytest.mark.parametrize("fill", [0, 255])
@pytest.mark.parametrize("color", [False, True])
def test_empty_or_constant_is_exact_identity(fill, color):
    image = (
        np.full((7, 8, 3), (41, 47, 116), np.uint8)
        if color
        else np.full((7, 8), 65, np.uint8)
    )
    ref = np.full((7, 8), fill, np.uint8)
    out, details, _ = pipeline(image, [selection()], template_image=ref)
    info = details[0]["report"]["equalization"]
    assert np.array_equal(out, image)
    assert info["changed"] == 0 and info["before"] == info["after"]
    assert (info["before"] is None) == (fill == 0)


def test_bgr_selected_luminance_and_actual_output_range():
    image = np.uint8([[[76, 61, 87], [65, 35, 86], [245, 255, 137], [149, 62, 104]]])
    before = image.copy()
    ref = np.uint8([[255, 255, 0, 255]])
    out, details, _ = pipeline(image, [selection()], template_image=ref)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2Lab)
    lab[0, [0, 1, 3], 0] = [128, 0, 255]
    expected = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    expected[ref == 0] = before[ref == 0]
    assert np.array_equal(image, before) and np.array_equal(out, expected)
    info = details[0]["report"]["equalization"]
    actual = cv2.cvtColor(out, cv2.COLOR_BGR2Lab)[:, :, 0][ref > 0]
    assert info["plane"] == "Lab L"
    assert info["after"] == [actual.min(), actual.max()]


@pytest.mark.parametrize(
    "key,token",
    [
        ("paint_mask", "shell"),
        ("seed_cut", "shell"),
        ("seed_water", "flange"),
        ("mask_logic", "shell"),
    ],
)
def test_api_and_standalone_chain(key, token):
    src = samples[token]
    ref = np.full(src.shape[:2], 255, np.uint8)
    ref[::2, ::2] = 0
    patch = client.post("/api/template", content=png(ref)).json()["token"]
    steps = [
        selection(key, edge=-1, invert="反选"),
        dict(op="invert", params={}, enabled=True),
    ]
    response = client.post(
        "/api/render",
        json=dict(
            token=token, template=patch, focus=0, recipe=dict(version=1, steps=steps)
        ),
    )
    assert response.status_code == 200, response.text[:170]
    body = response.json()
    assert not body["warning"]
    ns = {"__name__": "test"}
    exec(body["code"], ns)
    out, report, mask = ns["process_outputs"](src, ref)
    assert report == {"1": body["details"][0]["report"]}
    assert png(out) == base64.b64decode(body["image"]["url"].split(",")[1])
    assert png(mask) == base64.b64decode(body["mask"]["url"].split(",")[1])
    assert np.array_equal(255 - out[mask == 0], src[mask == 0])
    assert report["1"]["equalization"]["changed"] == np.count_nonzero(
        np.any(255 - out != src, axis=2)
    )
    assert body["stepCode"] == script(steps[:1])
