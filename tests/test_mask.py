"""标注、掩码和透明像素均按独立数据验证。"""

import base64
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app, samples
from engine import pipeline, run, validate_recipe
from operators import MASK_KEYS, OPS, SHAPE_KEYS
from runtime import png

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})
root = Path(__file__).resolve().parents[1]


def step(k, **kw):
    return dict(
        op=k,
        enabled=True,
        params={**{v["key"]: v["default"] for v in OPS[k]["params"]}, **kw},
    )


def render(steps, **kwargs):
    return client.post(
        "/api/render",
        json={
            "token": "shell",
            "focus": len(steps) - 1,
            "recipe": dict(version=1, steps=steps),
            **kwargs,
        },
    )


def raw(image):
    return base64.b64decode(image["url"].split(",")[1])


def read(image):
    return cv2.imdecode(np.frombuffer(raw(image), np.uint8), -1)


@pytest.mark.parametrize("key", MASK_KEYS + SHAPE_KEYS)
def test_mask_cli(key, tmp_path):
    ref = samples["damage"]
    patch = client.post("/api/template", content=png(ref)).json()["token"]
    r = render([step(key)], template=patch)
    assert r.status_code == 200, r.text[:130]
    result = r.json()
    assert result["stepCode"] == result["code"]
    (tmp_path / "脚本.py").write_text(result["code"], encoding="utf-8")
    (tmp_path / "图像.png").write_bytes(png(samples["shell"]))
    cmd = [sys.executable, "脚本.py", "图像.png", "结果.png", "--report", "数据.json"]
    if OPS[key]["external"]:
        (tmp_path / "参考.png").write_bytes(png(ref))
        cmd += ["--template", "参考.png"]
    if key in MASK_KEYS:
        cmd += ["--mask", "区域.png"]
    subprocess.run(cmd, cwd=tmp_path, check=True)
    assert (tmp_path / "结果.png").read_bytes() == raw(result["image"])
    if key in MASK_KEYS:
        assert (tmp_path / "区域.png").read_bytes() == raw(result["mask"])
        assert json.loads((tmp_path / "数据.json").read_text(encoding="utf-8")) == {
            "1": result["details"][0]["report"]
        }
        assert set(np.unique(read(result["mask"]))) == {0, 255}


RECT = [
    [1, 0, [[2500, 2000], [7500, 2000], [7500, 8000], [2500, 8000]]],
    [0, 3, [[5000, 5000]]],
]


@pytest.mark.parametrize(
    "style", ["二值掩码", "前景黑底", "叠加检查", "透明抠图", "紧裁透明"]
)
def test_mask_pixels(style):
    src = np.arange(101 * 101, dtype=np.uint8).reshape(101, 101)
    tok = client.post("/api/upload", content=png(src)).json()["token"]
    r = render([step("paint_mask", marks=RECT, output=style)], token=tok).json()
    mask = read(r["mask"])
    out = read(r["image"])
    truth = np.zeros_like(src)
    truth[20:81, 25:76] = 255
    cv2.circle(truth, (50, 50), 3, 0, -1)
    assert np.array_equal(mask, truth)
    d = r["details"][0]["report"]
    assert d["bbox"] == [25, 20, 51, 61] and d["mask_pixels"] == np.count_nonzero(truth)
    # 孔洞不参与像素统计，紧裁输出仍使用输入图坐标。
    assert d["centroid"] == [50, 50]
    assert d["touching_edges"] == []
    assert d["bbox_fill"] == pytest.approx(np.count_nonzero(truth) / (51 * 61))
    assert d["mean"][0] == pytest.approx(src[truth > 0].mean())
    assert d["std"][0] == pytest.approx(src[truth > 0].std())
    if "透明" in style:
        assert r["frame"]["channels"] == 4 and r["image"]["type"] == "BGRA"
        expected = np.where(mask, src, 0)
        if style == "紧裁透明":
            mask = mask[20:81, 25:76]
            expected = expected[20:81, 25:76]
        assert np.array_equal(out[:, :, 3], mask)
        assert np.array_equal(out[:, :, 0], expected)
        assert np.all(out[mask == 0] == 0)
    elif style == "叠加检查":
        assert out.shape == (101, 101, 3)
    else:
        assert np.array_equal(
            out, truth if style == "二值掩码" else np.where(truth, src, 0)
        )


def test_transform_and_intermediate():
    a = samples["shell"]

    def area(**kw):
        return pipeline(a, [step("paint_mask", marks=RECT, **kw)])[0]

    assert np.array_equal(255 - area(), area(invert="反选"))
    assert area(edge=-2).sum() < area().sum() < area(edge=2).sum()
    steps = [
        step("gaussian_pyramid", layers=1),
        step("paint_mask", marks=RECT),
        step("invert"),
    ]
    body = render(steps, focus=1).json()
    assert read(body["mask"]).shape == (260, 340)
    assert np.array_equal(read(body["mask"]), 255 - read(body["image"]))
    assert render(steps, focus=1, thumbnail=True).json()["mask"] is None
    steps[1]["params"]["output"] = "透明抠图"
    assert render(steps).status_code == 400
    intermediate = render(steps, focus=1, preview=1).json()
    assert (
        "末步" in intermediate["warning"]
        and not intermediate["code"]
        and intermediate["previewCode"]
    )
    steps[2]["enabled"] = False
    assert render(steps).json()["frame"]["channels"] == 4


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "import",
        [[True, 2, [[0, 2]]]],
        [[4, 2, [[0, 2]]]],
        [[1, 0, [[0, 1]]]],
        [[1, -1, [[0, 0]]]],
        [[1, 2, [[0, 10001]]]],
        [[1, 2, [[0.0, 1]]]],
        [[1, 2, [[1, 1]] * 1801]],
        [[1, 2, [[2, 3]]]] * 101,
    ],
)
def test_bad_marks(bad):
    assert render([step("paint_mask", marks=bad)]).status_code == 400


def test_empty_and_limits():
    for key in ("seed_cut", "seed_water", "retouch"):
        assert render([step(key, marks=[])]).status_code == 400
    assert render([step("paint_mask", marks=[], output="紧裁透明")]).status_code == 400
    assert render([step("mask_logic")]).status_code == 400
    pure = np.zeros((200, 200), np.uint8)
    with pytest.raises(ValueError, match="纯色"):
        pipeline(pure, [step("seed_cut")])
    with pytest.raises(ValueError, match="同尺寸"):
        pipeline(pure, [step("mask_logic")], template_image=pure[1:])
    with pytest.raises(ValueError, match="150 万"):
        pipeline(np.zeros((1501, 1000), np.uint8), [step("paint_mask")])
    with pytest.raises(ValueError, match="100 万"):
        pipeline(np.zeros((1001, 1000), np.uint8), [step("seed_cut")])


def test_cutout_and_repair():
    def demo(name):
        return validate_recipe(
            json.loads(
                (root / "recipes" / (name + ".json")).read_text(encoding="utf-8")
            )
        )

    mask = {}
    result, details, _ = pipeline(
        samples["shell"], demo("shell-cut"), capture=mask, focus=0
    )
    x, y, w, h = details[0]["report"]["bbox"]
    assert 240 < w < 275 and 420 < h < 465
    assert np.array_equal(result[:, :, 3], mask["mask"][y : y + h, x : x + w])
    assert (
        mask["mask"][260, 330] == 255
        and mask["mask"][100, 290] == 0
        and mask["mask"][380, 403] == 0
    )
    src = samples["damage"]
    repaired = pipeline(src, demo("damage-fix"), capture=mask, focus=0)[0]
    assert np.array_equal(src[mask["mask"] == 0], repaired[mask["mask"] == 0])
    assert np.any(src != repaired)


def test_logic_and_features():
    a = np.zeros((120, 110), np.uint8)
    ref = a.copy()
    ref[:, 60:] = 255
    sel = pipeline(a, [step("paint_mask")])[0]
    for mode, expected in [
        ("交集", ref & sel),
        ("并集", ref | sel),
        ("异或", ref ^ sel),
        ("仅参考", ref),
        ("参考减手绘", ref & ~sel),
    ]:
        assert np.array_equal(
            pipeline(a, [step("mask_logic", combine=mode)], template_image=ref)[0],
            expected,
        )
    assert not run(a, "phase_color", step("phase_color")["params"]).any()
    assert np.all(run(a, "texture_code", step("texture_code")["params"]) == 255)
    cv2.circle(a, (50, 60), 35, 255, 3)
    assert pipeline(a, [step("hull_mask")])[0][60, 50] == 255
    assert np.any(pipeline(a, [step("ellipse_fit")])[0][:, :, 0] != a)
    b = np.full((32, 32, 3), [146, 137, 32], np.uint8)
    assert np.all(pipeline(b, [step("lab_key", delta=0)])[0] == 255)


def test_preserve_terminal_rule():
    steps = [step("sift"), step("paint_mask", output="紧裁透明")]
    assert render(steps).status_code == 400
    assert "末步" in render(steps, preview=0).json()["warning"]


def test_multiple_masks_and_collision(tmp_path):
    steps = [
        step("paint_mask", marks=RECT, output="前景黑底"),
        step("paint_mask", output="透明抠图"),
    ]
    first = render(steps, focus=0).json()
    last = render(steps).json()
    assert raw(first["mask"]) != raw(last["mask"])
    (tmp_path / "lab.py").write_text(last["code"], encoding="utf-8")
    (tmp_path / "input.png").write_bytes(png(samples["shell"]))
    cmd = [sys.executable, "lab.py", "input.png", "out.png", "--mask"]
    for bad in ["out.png", "input.png", "mask.jpg"]:
        assert (
            subprocess.run(cmd + [bad], cwd=tmp_path, capture_output=True).returncode
            == 2
        )
        assert not (tmp_path / "out.png").exists()
    subprocess.run(cmd + ["mask.png"], cwd=tmp_path, check=True)
    assert (tmp_path / "mask.png").read_bytes() == raw(last["mask"])
    assert (tmp_path / "out.png").read_bytes() == raw(last["image"])
    assert (tmp_path / "input.png").read_bytes() == png(samples["shell"])


def test_batch_alpha(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.png").write_bytes(png(samples["shell"]))
    recipe = tmp_path / "r.json"
    steps = [step("paint_mask", marks=RECT, output="紧裁透明")]
    recipe.write_text(json.dumps(dict(version=1, steps=steps)), encoding="utf-8")
    subprocess.run(
        [sys.executable, root / "batch.py", recipe, src, tmp_path / "out"],
        check=True,
        cwd=tmp_path,
    )
    out = render(steps).json()
    assert (tmp_path / "out/a.png.png").read_bytes() == raw(out["image"])
    assert (
        json.loads((tmp_path / "out/manifest.jsonl").read_text(encoding="utf-8"))[
            "shape"
        ][2]
        == 4
    )


@pytest.mark.parametrize(
    "points,center,fill",
    [
        ([], None, None),
        ([(6, 1)], [6, 1], 1),
        ([(1, 2), (5, 2), (1, 4)], [7 / 3, 8 / 3], 3 / 15),
    ],
)
def test_mask_geometry(points, center, fill):
    # 用暗色孔洞反选，验证跨分离区域的等权质心，背景亮度不应影响读数。
    src = np.arange(48, dtype=np.uint8).reshape(6, 8)
    ref = np.full_like(src, 255)
    for x, y in points:
        ref[y, x] = 0
    report = {}
    params = step("mask_logic", combine="仅参考", invert="反选")["params"]
    out = run(src, "mask_logic", params, ref, report=report)
    assert np.array_equal(out, 255 - ref)
    assert report["centroid"] == center
    assert report["bbox_fill"] == fill
    assert report["fraction"] == len(points) / src.size


def test_mask_touching_edges():
    src = np.zeros((5, 7), np.uint8)
    ref = np.zeros_like(src)
    ref[0, -1] = ref[4, 0] = 255
    for edge, expected in [(0, ["left", "top", "right", "bottom"]), (-1, [])]:
        report = {}
        params = step("mask_logic", combine="仅参考", edge=edge)["params"]
        run(src, "mask_logic", params, ref, report=report)
        assert report["touching_edges"] == expected
