import base64
import json
import math
import subprocess
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app
from engine import run, validate
from runtime import png

client = TestClient(app.app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})

METHODS = {
    "最近邻": (cv2.INTER_NEAREST, "INTER_NEAREST"),
    "线性": (cv2.INTER_LINEAR, "INTER_LINEAR"),
    "三次": (cv2.INTER_CUBIC, "INTER_CUBIC"),
    "Lanczos": (cv2.INTER_LANCZOS4, "INTER_LANCZOS4"),
}
BORDERS = {
    "填黑": (cv2.BORDER_CONSTANT, "BORDER_CONSTANT"),
    "复制": (cv2.BORDER_REPLICATE, "BORDER_REPLICATE"),
    "镜像": (cv2.BORDER_REFLECT_101, "BORDER_REFLECT_101"),
    "循环": (cv2.BORDER_WRAP, "BORDER_WRAP"),
}


def measure(a, **edits):
    params = dict(angle=37, scale=0.85, interp="线性", edge="填黑") | edits
    r = {}
    source = a.copy()
    out = run(a, "rotate", params, report=r)
    assert out.shape == a.shape and out.dtype == np.uint8
    np.testing.assert_array_equal(a, source)
    json.dumps(r, allow_nan=False)
    return out, r


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (13, 23)])
@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("interp", METHODS)
@pytest.mark.parametrize("edge", BORDERS)
def test_native_and_matrix_reference(shape, color, interp, edge):
    h, w = shape
    y, x = np.indices(shape)
    a = np.uint8((x * 9 + y * 11) % 256)
    if color:
        a = np.stack((a, 255 - a, a // 2), axis=-1)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    alpha, beta = 0.85 * math.cos(math.radians(37)), 0.85 * math.sin(math.radians(37))
    expected = np.array(
        [
            [alpha, beta, (1 - alpha) * cx - beta * cy],
            [-beta, alpha, beta * cx + (1 - alpha) * cy],
        ]
    )
    native = cv2.getRotationMatrix2D((cx, cy), 37, 0.85)
    out, r = measure(a, interp=interp, edge=edge)
    np.testing.assert_allclose(r["source_to_output_2x3"], expected, atol=1e-14)
    np.testing.assert_array_equal(r["source_to_output_2x3"], native)
    assert r["center_xy"] == [cx, cy] and r["input_wh"] == r["output_wh"] == [w, h]
    assert r["coordinate_system"] == "pixel_centers_xy_right_down"
    assert r["interpolation"] == METHODS[interp][1]
    assert r["border_type"] == BORDERS[edge][1]
    assert r["border_value"] == (0 if edge == "填黑" else None)
    np.testing.assert_array_equal(
        out,
        cv2.warpAffine(
            a,
            native,
            (w, h),
            flags=METHODS[interp][0],
            borderMode=BORDERS[edge][0],
            borderValue=0,
        ),
    )


def test_non_square_direction_and_crop_center_and_masks():
    a = np.zeros((5, 7), np.uint8)
    a[1, 4] = 255
    out, r = measure(a, angle=90, scale=1, interp="最近邻")
    assert np.argwhere(out == 255).tolist() == [[1, 2]]
    mapped = np.asarray(r["source_to_output_2x3"]) @ [4, 1, 1]
    np.testing.assert_allclose(mapped, [2, 1], atol=1e-12)
    a = np.arange(35, dtype=np.uint8).reshape(5, 7)
    for edge in BORDERS:
        out, _ = measure(a, angle=180, scale=1, interp="最近邻", edge=edge)
        np.testing.assert_array_equal(out, a[::-1, ::-1])
    a = np.zeros((13, 23), np.uint8)
    a[3:11, 6:17] = 255
    near, _ = measure(a, interp="最近邻")
    linear, _ = measure(a, interp="线性")
    assert set(np.unique(near)) <= {0, 255}
    assert any(0 < value < 255 for value in np.unique(linear))


def test_complete_legacy_schema_and_invalid_parameters():
    old = dict(angle=21, scale=0.6)
    assert validate("rotate", old) == old | dict(interp="线性", edge="填黑")
    for p in (old | {"interp": "线性"}, old | {"edge": "填黑"}, old | {"unknown": 0}):
        with pytest.raises(ValueError):
            validate("rotate", p)
    for p in (dict(angle=181), dict(scale=0), dict(interp="区域"), dict(edge="未知")):
        with pytest.raises(ValueError):
            measure(np.zeros((5, 7), np.uint8), **p)
    with pytest.raises(ValueError, match="4096"):
        measure(np.broadcast_to(np.uint8(0), (1, 4097)))


@pytest.mark.parametrize("color", [False, True])
def test_legacy_recipe_import_and_standalone_exact_old_output(tmp_path, color):
    y, x = np.indices((37, 61))
    g = np.uint8((x * 7 + y * 11) % 256)
    a = np.stack([g, g // 2, 255 - g], axis=-1) if color else g
    params = dict(angle=-42, scale=1.35)
    expected = cv2.warpAffine(a, cv2.getRotationMatrix2D((30, 18), -42, 1.35), (61, 37))
    recipe = dict(version=1, steps=[dict(op="rotate", enabled=True, params=params)])
    checked = client.post("/api/recipe", json=recipe)
    assert checked.status_code == 200
    assert checked.json()["steps"][0]["params"] == params | dict(
        interp="线性", edge="填黑"
    )
    token = client.post("/api/upload", content=png(a)).json()["token"]
    response = client.post(
        "/api/render", json=dict(recipe=recipe, token=token, focus=0)
    )
    assert response.status_code == 200, response.text[:200]
    result = response.json()
    assert not result["warning"] and result["code"] == result["stepCode"]
    assert base64.b64decode(result["image"]["url"].split(",")[1]) == png(expected)
    (tmp_path / "input.png").write_bytes(png(a))
    (tmp_path / "rotate.py").write_text(result["code"], encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "rotate.py",
            "input.png",
            "output.png",
            "--report",
            "report.json",
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    assert (tmp_path / "output.png").read_bytes() == png(expected)
    assert json.loads((tmp_path / "report.json").read_text()) == {
        "1": result["details"][0]["report"]
    }
