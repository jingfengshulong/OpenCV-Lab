import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as server
import engine
from operators import OPS
from preview_cache import PreviewCache
from runtime import png

client = TestClient(
    server.app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"}
)


def step(key, enabled=True, **params):
    defaults = {p["key"]: p["default"] for p in OPS[key]["params"]}
    return {"op": key, "enabled": enabled, "params": {**defaults, **params}}


def body(steps, token="sample", **kw):
    return {"token": token, "recipe": {"version": 1, "steps": steps}, **kw}


def pixels(pic):
    data = base64.b64decode(pic["url"].partition(",")[2])
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


def compare(image, expected):
    h, w = expected.shape[:2]
    assert (image["width"], image["height"]) == (w, h)
    s = min(1, 256 / max(w, h))
    target = max(1, round(w * s)), max(1, round(h * s))
    expected = cv2.resize(expected, target, interpolation=cv2.INTER_AREA)
    actual = pixels(image["thumbnail"])
    assert np.array_equal(actual, expected)
    assert max(actual.shape[:2]) <= 256


def test_one_full_resolution_pass_and_exact_frames(monkeypatch):
    src = np.random.default_rng(114).integers(0, 256, (387, 659, 3), dtype=np.uint8)
    token = client.post("/api/upload", content=png(src)).json()["token"]
    steps = [
        step("grayscale"),
        step("median", enabled=False),
        step("gaussian", k=7, sigma=1.5),
        step("canny"),
    ]
    orig_run = engine.run
    calls = []

    def counted(a, key, *args, **kwargs):
        calls.append((key, a.shape[:2]))
        return orig_run(a, key, *args, **kwargs)

    monkeypatch.setattr(engine, "run", counted)
    result = client.post("/api/step-previews", json=body(steps, token)).json()
    assert calls == [(s["op"], src.shape[:2]) for s in steps if s["enabled"]]
    assert result["warning"] is None and result["frames"] == [0, 1, 1, 2, 3]
    assert len(result["images"]) == 4
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 1.5)
    edge = orig_run(blur, "canny", steps[-1]["params"])
    for i, ref in zip(result["frames"], [src, gray, gray, blur, edge]):
        compare(result["images"][i], ref)


def test_real_alpha_and_ordinary_intermediate_are_unchanged():
    steps = [
        step(
            "paint_mask",
            output="紧裁透明",
            marks=[[1, 0, [[2000, 1500], [8000, 7000], [2000, 7000]]]],
        ),
        step("grayscale"),
    ]
    data = client.post("/api/step-previews", json=body(steps, "shell")).json()
    assert data["frames"] == [0, 1] and "第 2 步" in data["warning"]
    mid = client.post("/api/render", json=body(steps, "shell", preview=0)).json()
    full = pixels(mid["image"])
    assert full.shape[2] == 4 and full[:, :, 3].min() < full[:, :, 3].max()
    compare(data["images"][1], full)
    assert mid["warning"] == data["warning"]
    assert client.post("/api/render", json=body(steps, "shell")).status_code == 400


def test_first_failure_and_template_routing():
    source = server.samples["sample"]
    steps = [step("pair_diff"), step("grayscale")]
    first = client.post("/api/step-previews", json=body(steps)).json()
    assert first["frames"] == [0] and "第 1 步" in first["warning"]
    tok = client.post("/api/template", content=png(255 - source)).json()["token"]
    data = client.post("/api/step-previews", json=body(steps, template=tok)).json()
    assert data["warning"] is None and data["frames"] == [0, 1, 2]
    expected = pixels(
        client.post("/api/render", json=body(steps, template=tok)).json()["image"]
    )
    compare(data["images"][2], expected)


@pytest.mark.parametrize("count", [0, 16])
def test_empty_and_disabled_capacity(count):
    data = client.post(
        "/api/step-previews", json=body([step("median", enabled=False)] * count)
    ).json()
    assert len(data["images"]) == 1 and data["frames"] == [0] * (count + 1)
    assert data["warning"] is None


def test_recipe_and_source_guards():
    assert (
        client.post(
            "/api/step-previews", json=body([step("grayscale")] * 17)
        ).status_code
        == 400
    )
    assert (
        client.post("/api/step-previews", json=body([], "expired")).status_code == 404
    )


def test_observer_bypasses_a_warm_prefix():
    source = server.samples["sample"]
    steps = [step("median"), step("gaussian"), step("canny")]
    cache = PreviewCache()
    opts = dict(preview_cache=cache, source_token="sample", focus=2)
    engine.pipeline(source, steps, **opts)
    assert any(d.get("cached") for d in engine.pipeline(source, steps, **opts)[1])
    seen = []
    _, details, warning = engine.pipeline(
        source, steps, **opts, observe=lambda i, a: seen.append(i)
    )
    assert (
        seen == [0, 1, 2]
        and not any(d.get("cached") for d in details)
        and warning is None
    )
