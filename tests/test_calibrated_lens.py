"""Calibration reports, exact recipe values, pixel grid and replay contracts."""

import base64
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_calibrate_chessboard import POSES, add, manifest, points, report

import app
from calibrate_chessboard import fit_report, write_new_json
from engine import export, run, validate
from runtime import png

KEY = "calibrated_lens"
DISTORTION = "distortion_k1_k2_p1_p2_k3"
MODEL = {
    "version": 1,
    "input_wh": [101, 71],
    "camera_matrix": [[91.01234567890123, 0, 38.04], [0, 107.03, 30.25], [0, 0, 1]],
    DISTORTION: [0.22, 0.08, 0.012, -1.2345678901234567e-9, 0.023],
}


def params(model):
    return dict(calibration=model, border="replicate", interpolation="nearest")


def step(model):
    return dict(op=KEY, enabled=True, params=params(model))


def test_fitted_model_api_and_export(tmp_path):
    rows = [
        add(tmp_path, f"private-view-{i}.png", report(points(r, t)))
        for i, (r, t) in enumerate(POSES)
    ]
    path = tmp_path / "camera.json"
    write_new_json(path, fit_report(manifest(tmp_path, rows), 2, 25, "mm"))
    full = json.loads(path.read_text(encoding="utf8"))
    assert len(full["views"]) == len(POSES)
    model = {k: full[k] for k in MODEL}
    client = TestClient(
        app.app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"}
    )
    recipe = dict(version=1, steps=[step(model)])
    assert client.post("/api/recipe", json=recipe).json() == recipe
    # Never embed the entire report or arbitrary metadata via a direct recipe.
    bad = client.post("/api/recipe", json=dict(version=1, steps=[step(full)]))
    assert bad.status_code == 400 and "private-view" not in bad.text
    body = dict(token="lens_grid", recipe=recipe, focus=0)
    result = client.post("/api/render", json=body).json()
    assert not result["warning"] and "private-view" not in result["code"]
    image = app.samples["lens_grid"]
    k = np.array(model["camera_matrix"])
    d = np.array(model[DISTORTION])
    mx, my = cv2.initUndistortRectifyMap(k, d, None, k, (640, 480), cv2.CV_32FC1)
    expected = cv2.remap(
        image, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE
    )
    assert base64.b64decode(result["image"]["url"].split(",")[1]) == png(expected)
    ns = {"__name__": "test"}
    exec(result["code"], ns)
    out, reports = ns["process_data"](image)
    np.testing.assert_array_equal(out, expected)
    assert reports == {"1": result["details"][0]["report"]}
    assert reports["1"]["params"]["calibration"] == model
    assert reports["1"][DISTORTION] == model[DISTORTION]
    assert reports["1"]["camera_matrix"] == model["camera_matrix"]
    recipe["steps"].insert(
        0, dict(op="resize", enabled=True, params=dict(percent=50, interp="区域"))
    )
    mismatch = client.post("/api/render", json=body)
    assert mismatch.status_code == 400 and "320×240" in mismatch.text
    recipe["steps"][0]["enabled"] = False
    assert client.post("/api/render", json=body).json()["image"] == result["image"]


@pytest.mark.parametrize(
    "change",
    [
        {"version": True},
        {"input_wh": [101.0, 71]},
        {"input_wh": [1024, 1024]},
        {"input_wh": [4097, 1]},
        {"input_wh": [0, 71]},
        {"path": "private.png"},
        {"camera_matrix": [[90, 1, 38], [0, 107, 30], [0, 0, 1]]},
        {"camera_matrix": [[90, 0, 101], [0, 107, 30], [0, 0, 1]]},
        {"camera_matrix": [[5, 0, 38], [0, 107, 30], [0, 0, 1]]},
        {DISTORTION: [0, 0, 0, 0]},
        {DISTORTION: [0, 0, 0, 0, 0, 0, 0, 0]},
        *[
            {DISTORTION: [0, 0, 0, 0, v]}
            for v in [True, "0", np.nan, np.inf, 10.00001, -11, 10**500]
        ],
    ],
)
def test_reject_before_export(change):
    with pytest.raises(ValueError):
        export(KEY, params(MODEL | change))


def test_precision_identity_mismatch_and_map_limits():
    a = np.random.default_rng(109).integers(256, size=(71, 101), dtype=np.uint8)
    p = params(MODEL)
    assert validate(KEY, p) == p
    ns = {"__name__": "test"}
    exec(export(KEY, p), ns)
    out, data = ns["process_data"](a)
    assert data["1"]["params"] == p and data["1"][DISTORTION] == MODEL[DISTORTION]
    assert not np.array_equal(a, out)
    for image in (a.T, a[:-1]):
        with pytest.raises(ValueError, match="input_wh"):
            ns["process"](image)
    zero = params(MODEL | {DISTORTION: [0] * 5})
    copy = run(a, KEY, zero)
    assert np.array_equal(a, copy) and not np.shares_memory(a, copy)
    unsafe = MODEL | {
        "camera_matrix": [[6, 0, 50], [0, 6, 35], [0, 0, 1]],
        DISTORTION: [0, 0, 0, 0, 10],
    }
    with pytest.raises(ValueError, match="安全范围"):
        run(a, KEY, params(unsafe))
