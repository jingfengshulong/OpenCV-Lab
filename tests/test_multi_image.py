import base64
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app, cache, templates
from runtime import MAX_BYTES, png

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"x-lab": "1"})
resize = {"op": "resize", "enabled": True, "params": {"percent": 50, "interp": "区域"}}


def post(data, steps=(), **kw):
    config = json.dumps({"recipe": {"version": 1, "steps": list(steps)}, **kw})
    return client.post("/api/compare-image", content=config.encode() + b"\n" + data)


def pixels(image):
    return cv2.imdecode(
        np.frombuffer(base64.b64decode(image["url"].split(",")[1]), np.uint8),
        cv2.IMREAD_UNCHANGED,
    )


def test_full_resolution_pipeline_and_isolated_input_cache():
    keys = list(cache), list(templates)
    src = np.random.default_rng(1).integers(256, size=(64, 800, 3), dtype=np.uint8)
    r = post(png(src), [resize])
    assert r.status_code == 200
    data = r.json()
    assert data["inputFrame"] == {"width": 800, "height": 64}
    assert data["input"]["width"] == 640
    assert data["frame"] == {"width": 400, "height": 32}
    assert np.array_equal(
        pixels(data["image"]), cv2.resize(src, (400, 32), interpolation=cv2.INTER_AREA)
    )
    assert (list(cache), list(templates)) == keys


@pytest.mark.parametrize(
    "body", [b"bad", b"not json\nx", b"[]\nx", b"x" * 65537 + b"\nx"]
)
def test_invalid_header(body):
    assert client.post("/api/compare-image", content=body).status_code == 400


def test_image_failure_does_not_affect_next_image_or_limits():
    good = png(np.ones((41, 51), np.uint8))
    assert post(b"bad").status_code == 400
    assert post(b"X" * (MAX_BYTES + 1)).status_code == 400
    assert post(good, template="expired").status_code == 200
    assert post(good).status_code == 200
    assert (
        client.post(
            "/api/compare-image", content=b"x" * (MAX_BYTES + 65538)
        ).status_code
        == 413
    )


def test_shared_template_matches_main_preview(monkeypatch):
    src = np.arange(48 * 32, dtype=np.uint8).reshape(48, 32)
    ref = np.full_like(src, 100)
    monkeypatch.setitem(templates, "test-multi-ref", ref)
    step = {"op": "pair_diff", "enabled": True, "params": {"space": "灰度", "gain": 1}}
    valid = post(png(src), [step], template="test-multi-ref")
    assert valid.status_code == 200
    assert np.array_equal(pixels(valid.json()["image"]), cv2.absdiff(src, ref))
    assert post(png(src), [step], template="expired").status_code == 400


def test_compare_reference_cache_policy_is_shared_with_render(monkeypatch):
    # An unrelated image in a board must not keep an unused reference alive.
    from app import reference_image

    looked_up = []

    def observed(token):
        looked_up.append(token)
        return reference_image(token)

    monkeypatch.setattr("app.reference_image", observed)
    src = png(np.ones((30, 40), np.uint8))
    step = {
        "op": "pair_hist",
        "enabled": False,
        "params": {"space": "灰度", "bins": 8, "view": "保留输入"},
    }
    assert post(src, [step], template="stale-board-reference").status_code == 200
    assert not looked_up
    step["enabled"] = True
    rejected = post(src, [step], template="stale-board-reference")
    assert rejected.status_code == 400
    assert "参考图缓存已失效" in rejected.json()["error"]
    assert looked_up == ["stale-board-reference"]
