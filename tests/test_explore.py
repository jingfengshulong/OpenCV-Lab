"""按新增算子逐个调用 HTTP 接口，并在独立目录执行返回的脚本。"""

import base64
import subprocess
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app, samples
from engine import run
from operators import EXTRA_KEYS, OPS
from runtime import png

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"x-lab": "1"})


def item(key, **kwargs):
    params = {p["key"]: p["default"] for p in OPS[key]["params"]}
    return {"op": key, "enabled": True, "params": {**params, **kwargs}}


def post(steps, source="shapes", **kwargs):
    return client.post(
        "/api/render",
        json={"token": source, "recipe": {"version": 1, "steps": steps}, **kwargs},
    )


def pixels(data):
    return base64.b64decode(data["image"]["url"].split(",")[1])


def cli(tmp_path, code, src, expected):
    (tmp_path / "单独.py").write_text(code, encoding="utf-8")
    (tmp_path / "源.png").write_bytes(src)
    subprocess.run(
        [sys.executable, "单独.py", "源.png", "结果.png"], cwd=tmp_path, check=True
    )
    assert expected == (tmp_path / "结果.png").read_bytes()


@pytest.mark.parametrize("key", EXTRA_KEYS)
def test_operator_cli(tmp_path, key):
    source = {
        "sauvola": "paper",
        "flat_field": "paper",
        "gabor": "fabrics",
        "white_balance": "card",
        "tint": "card",
    }.get(key, "shapes")
    step = item(key)
    r = post([step], source, focus=0)
    assert r.status_code == 200, r.text[:180]
    data = r.json()
    assert data["stepCode"] == data["code"]
    assert data["details"][0]["input"]["channels"] == (1 if source == "paper" else 3)
    out = run(samples[source], key, step["params"])
    assert pixels(data) == png(out)
    cli(tmp_path, data["code"], png(samples[source]), pixels(data))


@pytest.mark.parametrize("name", samples)
def test_demo(name):
    data = client.post("/api/recall", json={"token": name}).json()
    assert pixels(data) == png(samples[name])
    assert pixels(post([], name).json()) == pixels(data)


def test_prefix_and_step_script(tmp_path):
    steps = [item("gaussian_pyramid", layers=1), item("gabor"), item("invert")]
    results = [post(steps, preview=i, focus=1).json() for i in range(3)]
    assert results[1]["frame"] == {"width": 400, "height": 270, "channels": 1}
    cli(tmp_path, results[1]["stepCode"], pixels(results[0]), pixels(results[1]))
    cli(tmp_path, results[1]["previewCode"], png(samples["shapes"]), pixels(results[1]))
    cli(tmp_path, results[1]["code"], png(samples["shapes"]), pixels(results[2]))


def test_image_preview():
    r = post([item("border", margin=88)], "sample", thumbnail=True).json()
    assert r["frame"]["width"] == 1176 and r["image"]["width"] == 640
    assert r["frame"]["height"] == 976
    assert post([], thumbnail=1).status_code == 400
    assert post([], focus=0).status_code == 400
    assert post([], focus=False).status_code == 400


def test_photometry():
    color = np.uint8([[[0, 0, 0], [99, 143, 30], [45, 32, 140]]])
    out = run(color, "chromaticity", {"floor": 1})
    assert out[0, 0].sum() == 0 and np.all(
        np.abs(out[0, 1:].sum(1).astype(int) - 255) <= 1
    )
    uniform = np.full((65, 57), 120, np.uint8)
    for key, value in [
        ("local_std", 0),
        ("flat_field", 205),
        ("retinex", 128),
        ("pyramid_detail", 128),
    ]:
        result = run(uniform, key, item(key)["params"])
        assert np.all(result == value), key


def test_topology():
    a = np.zeros((60, 60), np.uint8)
    cv2.circle(a, (30, 30), 22, 255, 5)
    holes = run(a, "fill_holes", item("fill_holes", output="仅孔洞")["params"])
    assert holes[30, 30] == 255 and not holes[0, 0] and not holes[30, 52]
    a = np.uint8([[0, 180, 215, 0, 180], [101, 0, 0, 0, 0]])
    result = run(a, "hysteresis", item("hysteresis")["params"])
    assert result.tolist() == [[0, 255, 255, 0, 0], [255, 0, 0, 0, 0]]


@pytest.mark.parametrize(
    "key,shape,config",
    [
        ("border", (33, 4096), {}),
        ("align_axis", (26, 30), {}),
        ("lsd", (4, 7), {}),
        ("watershed", (70, 70), {}),
        ("gaussian_pyramid", (2, 2), {}),
        ("hysteresis", (8, 8), {"high": 10}),
        ("skeleton", (1100, 1100), {}),
    ],
)
def test_guards(key, shape, config):
    with pytest.raises(ValueError):
        run(np.zeros(shape, np.uint8), key, item(key, **config)["params"])
