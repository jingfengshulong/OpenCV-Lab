"""Malformed local JSON must not turn error serialization into HTTP 500."""

import base64
import copy
import json

import pytest
from fastapi.testclient import TestClient

from app import app, cache, samples
from operators import OPS
from runtime import png

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


def post_raw(endpoint, text):
    return client.post(
        endpoint,
        content=text.encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )


@pytest.mark.parametrize(
    "endpoint", ["/api/recipe", "/api/render", "/api/step-previews", "/api/experiment"]
)
@pytest.mark.parametrize(
    "body",
    [
        "NaN",
        "Infinity",
        "-Infinity",
        "1e999",
        "[NaN, 1e999]",
        '[{"bad": -1e999}]',
        "null",
        "[]",
        '"text"',
        "{broken",
    ],
)
def test_invalid_root_json_returns_serializable_422(endpoint, body):
    # TestClient propagates exceptions; this reproduces the default handler's
    # previous JSONResponse serialization failure for non-finite root values.
    response = post_raw(endpoint, body)
    assert response.status_code == 422
    assert response.json() == {"error": "请求 JSON 格式或对象类型无效"}
    assert response.headers["cache-control"] == "no-store"


def parameters(key):
    return copy.deepcopy({p["key"]: p["default"] for p in OPS[key]["params"]})


def step(key, *, enabled=True, params=None):
    return {
        "op": key,
        "enabled": enabled,
        "params": parameters(key) if params is None else params,
    }


def recipe(*steps):
    return {"version": 1, "steps": list(steps)}


def check_both(config):
    for endpoint, payload in [
        ("/api/recipe", config),
        ("/api/render", {"token": "lens_grid", "recipe": config, "focus": 0}),
        ("/api/step-previews", {"token": "lens_grid", "recipe": config}),
    ]:
        # Raw JSON supports adversarially malformed numeric tokens without the
        # httpx client's more restrictive json= serializer.
        response = post_raw(endpoint, json.dumps(payload, allow_nan=True))
        assert response.status_code == 400, (endpoint, response.text)
        assert response.json()["error"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("camera_matrix", {"rows": 3}),
        ("camera_matrix", [[100, 0, 10], [0, 100, 10], [0, 0, True]]),
        ("camera_matrix", [[1e999, 0, 10], [0, 100, 10], [0, 0, 1]]),
        ("distortion_k1_k2_p1_p2_k3", [0, 0, 0, 0, 10**500]),
        ("distortion_k1_k2_p1_p2_k3", [0, 0, 0, [0], 0]),
        ("input_wh", [640, False]),
        ("input_wh", [640, 480, 1]),
        ("version", True),
        ("view_metadata", {"path": "not-an-input-file"}),
    ],
)
def test_nested_calibration_rejected_even_on_disabled_step(field, value):
    for enabled in (True, False):
        params = parameters("calibrated_lens")
        params["calibration"][field] = value
        config = recipe(
            step("grayscale"), step("calibrated_lens", enabled=enabled, params=params)
        )
        check_both(config)


def test_invalid_mixed_step_types_and_bounded_nested_values():
    for bad in [
        {"op": ["grayscale"], "enabled": False, "params": {}},
        {"op": "nonexistent", "enabled": False, "params": {}},
        {"op": "grayscale", "enabled": 1, "params": {}},
        {"op": "gaussian", "enabled": False, "params": {"k": 9, "sigma": float("nan")}},
        {"op": "grayscale", "enabled": False, "params": {}, "extra": True},
        {"op": "grayscale", "enabled": False, "params": {"extra": [[{}]]}},
    ]:
        check_both(recipe(step("grayscale"), bad))
    # A deep but small wrong-root structure is rejected, never serialized back
    # through FastAPI's validation error. Python JSON depth limits may yield 400.
    deep = "[" * 1200 + "0" + "]" * 1200
    response = post_raw("/api/recipe", deep)
    assert response.status_code in (400, 422)
    assert response.json()
    assert post_raw("/api/recipe", " " * 65537).status_code == 413


def test_invalid_request_does_not_poison_exact_valid_calibrated_render():
    p = parameters("calibrated_lens")
    # Exact finite decimal values, not coerced to slider precision.
    p["calibration"]["camera_matrix"][0][0] = 511.1234567891234
    p["calibration"]["distortion_k1_k2_p1_p2_k3"][4] = 0.01234567891234
    config = recipe(step("calibrated_lens", params=p))
    assert client.post("/api/recipe", json=config).json() == config
    payload = {"recipe": config, "token": "lens_grid", "focus": 0}
    before = client.post("/api/render", json=payload).json()
    assert before["warning"] is None or not before["warning"]
    assert before["details"][0]["report"]["params"] == p
    snapshot = set(cache)
    assert post_raw("/api/render", "[NaN]").status_code == 422
    bad = copy.deepcopy(config)
    bad["steps"][0]["params"]["calibration"]["input_wh"] = [639, 480]
    response = client.post("/api/render", json=payload | {"recipe": bad})
    assert response.status_code == 400 and "input_wh" in response.text
    after = client.post("/api/render", json=payload).json()
    assert set(cache) == snapshot
    for key in ["image", "stepCode", "code"]:
        assert before[key] == after[key]
    assert before["details"][0]["report"] == after["details"][0]["report"]
    for key in ["stepCode", "code"]:
        ns = {"__name__": "test"}
        exec(after[key], ns)
        out, reports = ns["process_data"](samples["lens_grid"])
        assert png(out) == base64.b64decode(after["image"]["url"].split(",", 1)[1])
        assert reports["1"] == after["details"][0]["report"]
