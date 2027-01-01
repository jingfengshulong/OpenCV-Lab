"""形态学核的离散网格、方向、旧配方与脚本复现。"""

import base64
import subprocess
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app
from engine import run
from runtime import png

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


def params(**edits):
    return {"mode": "膨胀", "shape": "椭圆", "k": 5, "n": 1, **edits}


def recipe(**edits):
    step = dict(op="morphology", params=params(**edits), enabled=True)
    return {"version": 1, "steps": [step]}


def test_grid_matches_all_presets():
    specs = client.get("/api/init").json()["ops"]
    shape = next(op for op in specs if op["id"] == "morphology")["params"][1]
    assert set(shape["elements"]) == set(shape["options"])
    image = np.zeros((25, 25), np.uint8)
    image[12, 12] = 255
    for name, grids in shape["elements"].items():
        assert set(grids) == {str(k) for k in range(3, 22, 2)}
        for side, rows in grids.items():
            k = int(side)
            out = run(image, "morphology", params(shape=name, k=k))
            mask = np.array([list(row) for row in rows], dtype=np.uint8)
            start = 12 - k // 2
            assert mask.shape == (k, k)
            assert np.array_equal(out[start : start + k, start : start + k], mask * 255)
            assert np.array_equal(
                out, run(image, "morphology", params(shape=rows, k=k))
            )


def test_directional_opening():
    src = np.zeros((17, 17), np.uint8)
    src[2, 3:10] = 255
    src[6:13, 14] = 255
    for shape, row in [("水平线", 2), ("垂直线", 6)]:
        out = run(src, "morphology", params(shape=shape, mode="开运算"))
        assert out[row].any() and cv2.countNonZero(out) == 7
    assert not run(src, "morphology", params(shape="菱形", mode="开运算")).any()


@pytest.mark.parametrize(
    "name,code",
    [
        ("矩形", cv2.MORPH_RECT),
        ("十字", cv2.MORPH_CROSS),
        ("椭圆", cv2.MORPH_ELLIPSE),
    ],
)
def test_legacy_recipe(name, code):
    old = recipe(shape=name, mode="闭运算", n=2)
    assert client.post("/api/recipe", json=old).json() == old
    a = np.random.default_rng(7).integers(256, size=(37, 53, 3), dtype=np.uint8)
    expected = cv2.morphologyEx(
        a, cv2.MORPH_CLOSE, cv2.getStructuringElement(code, (5, 5)), iterations=2
    )
    assert np.array_equal(run(a, "morphology", old["steps"][0]["params"]), expected)


@pytest.mark.parametrize(
    "shape",
    [
        [],
        ["000"] * 3,
        ["001"] * 2,
        ["001", "01", "101"],
        ["002"] * 3,
        ["01１"] * 3,
        [None] * 3,
        [[0, 1, 0]] * 3,
        "自定义",
        {"kernel": []},
    ],
)
def test_reject_bad_grid(shape):
    body = recipe(k=3, shape=shape)
    assert client.post("/api/recipe", json=body).status_code == 400
    assert (
        client.post("/api/render", json=dict(token="sample", recipe=body)).status_code
        == 400
    )


def test_asymmetric_anchor_and_export(tmp_path):
    # 只取中心右邻点，膨胀后孤立亮点向左移动两格，中心无需选中。
    a = np.zeros((15, 19), np.uint8)
    a[5, 10] = 255
    expected = np.zeros_like(a)
    expected[5, 8] = 255
    token = client.post("/api/upload", content=png(a)).json()["token"]
    config = recipe(k=3, shape=["000", "001", "000"], n=2)
    assert client.post("/api/recipe", json=config).json() == config
    body = client.post(
        "/api/render", json=dict(token=token, recipe=config, focus=0)
    ).json()
    assert base64.b64decode(body["image"]["url"].split(",")[1]) == png(expected)
    assert body["stepCode"] == body["code"]
    (tmp_path / "lab.py").write_text(body["code"], encoding="utf-8")
    (tmp_path / "输入.png").write_bytes(png(a))
    subprocess.run(
        [sys.executable, "-I", "lab.py", "输入.png", "结果.png"],
        cwd=tmp_path,
        check=True,
    )
    assert (tmp_path / "结果.png").read_bytes() == png(expected)
