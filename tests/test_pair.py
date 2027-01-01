"""双图功能回归，使用已知真值，不仅验证两套实现一致。"""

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
from engine import pipeline, run, script
from operators import MEASURED, OPS, PAIR_KEYS
from runtime import gray, png
from sample import chart_matrix

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})
a = samples["oblique"]
ref = samples["atlas"]


def step(key, **changes):
    params = {p["key"]: p["default"] for p in OPS[key]["params"]}
    return dict(op=key, params={**params, **changes}, enabled=True)


def render(steps, **options):
    return client.post(
        "/api/render",
        json={
            "token": "oblique",
            "template": "atlas",
            "recipe": {"version": 1, "steps": steps},
            **options,
        },
    )


@pytest.mark.parametrize("key", PAIR_KEYS)
def test_pair_cli(key, tmp_path):
    patch = client.post("/api/template", content=png(ref)).json()["token"]
    response = render([step(key)], template=patch, focus=0)
    assert response.status_code == 200, response.text[:180]
    body = response.json()
    assert patch not in body["code"] and body["stepCode"] == body["code"]
    (tmp_path / "运行.py").write_text(body["code"], encoding="utf-8")
    (tmp_path / "输入.png").write_bytes(png(a))
    cmd = [sys.executable, "运行.py", "输入.png", "结果.png", "--report", "结果.json"]
    if OPS[key]["external"]:
        (tmp_path / "参考.png").write_bytes(png(ref))
        cmd += ["--template", "参考.png"]
    subprocess.run(cmd, cwd=tmp_path, check=True)
    assert (tmp_path / "结果.png").read_bytes() == base64.b64decode(
        body["image"]["url"].split(",")[1]
    )
    data = json.loads((tmp_path / "结果.json").read_text(encoding="utf-8"))
    if key in MEASURED:
        assert data == {"1": body["details"][0]["report"]}
        assert data["1"]["params"] == step(key)["params"]
        if "points" in data["1"]:
            assert 0 < len(data["1"]["points"]) <= 450
    else:
        assert data == {}


@pytest.mark.parametrize("method", ["SIFT", "BRISK", "AKAZE", "ORB"])
def test_homography(method):
    out, details, _ = pipeline(
        a, [step("register_pair", method=method)], template_image=ref
    )
    data = details[0]["report"]
    assert data["norm"] == ("L2" if method == "SIFT" else "Hamming")
    assert data["inliers"] > 60 and data["inlier_ratio"] > 0.6
    errors = [m[-1] for m in data["matches"] if m[-2]]
    assert len(errors) == data["inliers"]
    assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(data["rmse_px"])
    assert max(errors) <= 3
    assert data["mae_gray"] < cv2.absdiff(gray(a), gray(ref)).mean()
    assert out.shape == ref.shape
    corners = np.float64([[[0, 0], [759, 0], [759, 519], [0, 519]]])
    mapped = cv2.perspectiveTransform(
        corners, np.float64(data["matrix"]) @ chart_matrix()
    )
    assert np.max(np.linalg.norm(mapped - corners, axis=2)) < 4


@pytest.mark.parametrize("view", ["配准图", "重叠差异", "重叠叠加", "有效掩码"])
def test_affine(view):
    matrix = np.float64([[0.94, -0.07, 54], [0.03, 0.97, 12]])
    right = cv2.warpAffine(ref, matrix, (825, 561), borderValue=(255, 255, 255))
    result, details, _ = pipeline(
        gray(ref),
        [step("register_pair", view=view, model="仿射")],
        template_image=right,
    )
    report = details[0]["report"]
    assert result.shape[:2] == right.shape[:2]
    assert result.ndim == (3 if view == "重叠叠加" else 2)
    assert (
        not np.any(result[0, 0])
        and 0.5 < report["coverage"] < 0.9
        and report["mae_gray"] < 3
    )
    assert np.allclose(report["matrix"], np.vstack([matrix, [0, 0, 1]]), atol=0.35)
    if view == "有效掩码":
        assert set(np.unique(result)) == {0, 255}
        assert np.mean(result > 0) == pytest.approx(report["coverage"])


@pytest.mark.parametrize("check", ["比值", "互检", "比值 + 互检"])
def test_unverified(check):
    result, details, _ = pipeline(
        a,
        [step("match_lines", model="不估计", check=check, limit=4)],
        template_image=ref,
    )
    assert result.shape == (520, 1520, 3)
    d = details[0]["report"]
    assert "matrix" not in d and "inliers" not in d
    assert d["candidates"] == len(d["matches"]) > 4
    assert all(m[-2:] == [None, None] for m in d["matches"])


@pytest.mark.parametrize("key", [k for k in PAIR_KEYS if OPS[k]["external"]])
def test_reference_required(key):
    for token in [None, "失效", {"path": "file:///unknown.png"}]:
        res = render([step(key)], template=token)
        assert res.status_code == 400 and "参考图" in res.json()["error"]
    skip = step(key)
    skip["enabled"] = False
    assert render([skip], template=None).status_code == 200


def test_failure_cases():
    spec = [step("register_pair")]
    for image in [
        np.zeros_like(a),
        samples["sample"],
        a[:20],
        np.zeros((1001, 1000), np.uint8),
    ]:
        with pytest.raises(ValueError):
            pipeline(image, spec, template_image=ref)
    blank = client.post("/api/template", content=png(np.zeros_like(a))).json()["token"]
    error = render(spec, template=blank)
    assert error.status_code == 400 and "关键点不足" in error.json()["error"]
    with pytest.raises(ValueError, match="4096"):
        pipeline(
            np.zeros((90, 2500), np.uint8),
            [step("match_lines")],
            template_image=np.zeros((90, 2200), np.uint8),
        )
    assert render([step("register_pair", method="unknown")]).status_code == 400
    assert render([step("register_pair", ratio=1)]).status_code == 400


def test_terminal_and_chain():
    chain = [step("match_lines"), step("grayscale")]
    assert render(chain).status_code == 400
    with pytest.raises(ValueError):
        script(chain)
    body = render(chain, preview=0).json()
    assert "末步" in body["warning"] and body["previewCode"] and not body["code"]
    chain[1]["enabled"] = False
    assert render(chain).status_code == 200
    chain = [step("grayscale"), step("register_pair"), step("pair_diff"), step("canny")]
    body = render(chain, focus=1).json()
    assert body["frame"]["channels"] == 1
    ns = {"__name__": "lab"}
    exec(body["code"], ns)
    img, data = ns["process_data"](a, ref)
    assert png(img) == base64.b64decode(body["image"]["url"].split(",")[1])
    assert data == {str(i + 1): body["details"][i]["report"] for i in (1, 2)}
    assert data["3"]["mae_gray"] == pytest.approx(data["2"]["mae_gray"])
    assert (
        render([step("orb"), step("grayscale"), step("register_pair")]).status_code
        == 400
    )


def test_pairs():
    left = np.uint8([[22, 33, 44]])
    right = np.uint8([[0, 127, 255]])
    assert run(left, "pair_mask", step("pair_mask")["params"], right).tolist() == [
        [0, 0, 44]
    ]
    assert run(
        left, "pair_mask", step("pair_mask", side="暗侧")["params"], right
    ).tolist() == [[22, 33, 0]]
    assert run(
        left, "pair_diff", step("pair_diff", gain=2)["params"], right
    ).tolist() == [[44, 188, 255]]
    assert np.array_equal(
        run(left, "pair_blend", step("pair_blend", weight=0)["params"], right)[:, :, 0],
        right,
    )
    for key in ("pair_diff", "pair_mask", "pair_blend"):
        with pytest.raises(ValueError, match="尺寸"):
            pipeline(left, [step(key)], template_image=ref)


def test_pair_batch(tmp_path):
    project = Path(__file__).resolve().parents[1]
    source = tmp_path / "图库"
    source.mkdir()
    (source / "图.png").write_bytes(png(a))
    (tmp_path / "参考.png").write_bytes(png(ref))
    cmd = [
        sys.executable,
        project / "batch.py",
        project / "recipes" / "atlas-after.json",
        source,
        "结果",
    ]
    assert subprocess.run(cmd, cwd=tmp_path, capture_output=True).returncode == 2
    subprocess.run(cmd + ["--template", "参考.png"], cwd=tmp_path, check=True)
    expected = render([step("register_pair", view="重叠差异")]).json()
    assert (tmp_path / "结果/图.png.png").read_bytes() == base64.b64decode(
        expected["image"]["url"].split(",")[1]
    )


@pytest.mark.parametrize("space", ["灰度", "HSV H-S", "Lab a-b"])
def test_pair_hist_known_distributions(space):
    # 两幅图的红绿占比分别为 3:1 和 1:3，颜色位置和图片尺寸都不同。
    red, green = [0, 0, 255], [0, 255, 0]
    left = np.uint8([[red, red, green, red]])
    right = np.uint8([[green, red], [green, green]] * 2)
    params = step("pair_hist", space=space)["params"]
    data = {}
    excess = run(left, "pair_hist", params, right, report=data)
    assert data["intersection"] == pytest.approx(0.5)
    assert data["bhattacharyya"] == pytest.approx(np.sqrt(1 - np.sqrt(3) / 2))
    assert excess.tolist() == [[170, 170, 0, 170]]
    params = {**params, "view": "重合区域"}
    assert np.array_equal(run(left, "pair_hist", params, right), 255 - excess)
    reverse = {}
    overlap = run(right, "pair_hist", params, left, report=reverse)
    assert overlap.tolist() == [[85, 255], [85, 85]] * 2
    for name in ("intersection", "bhattacharyya"):
        assert reverse[name] == pytest.approx(data[name])


def test_pair_hist_binning():
    # 仅改变位置与总像素数时分数不变。增加分箱数后，亮度差异才落在不同箱。
    left = np.uint8([[0, 64, 255]])
    right = cv2.cvtColor(np.uint8([[255, 64, 0]] * 2), cv2.COLOR_GRAY2BGR)
    params = step("pair_hist", space="灰度", bins=2)["params"]
    data = {}
    for bins in (2, 64):
        out = run(left, "pair_hist", {**params, "bins": bins}, right, report=data)
        assert not out.any()
        assert data["intersection"] == 1 and data["bhattacharyya"] == 0
    dark, mid = left[:, :1], left[:, 1:2]
    assert run(dark, "pair_hist", params, mid).item() == 0
    assert run(dark, "pair_hist", {**params, "bins": 4}, mid, report=data).item() == 255
    assert data["intersection"] == 0 and data["bhattacharyya"] == 1


def test_pair_hist_api_and_export():
    # 同一参考图测量预处理前后，第一次只读输入，第二次返回重合图。
    right = ref[::2, ::2].copy()
    token = client.post("/api/template", content=png(right)).json()["token"]
    card = client.post(
        "/api/gallery",
        json=dict(card="pair_hist", source="current", token="oblique", template=token),
    )
    assert card.status_code == 200 and card.json()["refSize"] == [380, 260]
    chain = [
        step("pair_hist", space="Lab a-b", view="保留输入"),
        step("invert"),
        step("pair_hist", space="灰度", view="重合区域", bins=7),
    ]
    body = render(chain, template=token, focus=0).json()
    first, _, last = body["details"]
    assert first["channels"] == 3 and last["channels"] == 1
    assert "Lab a-b" in first["conversion"]
    ns = {"__name__": "lab"}
    exec(body["stepCode"], ns)
    assert np.array_equal(ns["process"](a, right), a)
    exec(body["code"], ns)
    image, reports = ns["process_data"](a, right)
    assert reports == {"1": first["report"], "3": last["report"]}
    assert png(image) == base64.b64decode(body["image"]["url"].split(",")[1])
    assert abs(image.mean() / 255 - reports["3"]["intersection"]) <= 0.5 / 255
    for bad in [dict(bins=1), dict(bins=65), dict(space="RGB"), dict(view="")]:
        assert render([step("pair_hist", **bad)]).status_code == 400


@pytest.mark.parametrize(
    ("space", "mae", "mse"),
    [
        # BGR differences [0, 0, 200], [100, 0, 0] -> six equal-weight samples.
        ("BGR", 50.0, 50000 / 6),
        # OpenCV 8-bit grey rounds the corresponding differences to 60 and 11.
        ("灰度", 35.5, 3721 / 2),
    ],
)
def test_pair_diff_errors(space, mae, mse):
    left = np.uint8([[[0, 0, 200], [0, 0, 0]]])
    right = np.uint8([[[0, 0, 0], [100, 0, 0]]])
    for gain in (1, 10):
        out, details, _ = pipeline(
            left, [step("pair_diff", space=space, gain=gain)], template_image=right
        )
        d = details[0]["report"]
        expected = (
            np.array([[[0, 0, 200], [100, 0, 0]]])
            if space == "BGR"
            else np.array([[60, 11]])
        )
        np.testing.assert_array_equal(out, np.minimum(expected * gain, 255))
        assert (d["mae"], d["mse"], d["rmse"], d["psnr_db"]) == pytest.approx(
            (mae, mse, np.sqrt(mse), 10 * np.log10(255**2 / mse))
        )
        assert (d["mae_gray"], d["max_gray"]) == (35.5, 60)


@pytest.mark.parametrize("space", ["灰度", "BGR"])
def test_perfect_pair_diff(space):
    src = np.uint8([[1, 29, 255]])
    color = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
    out, details, _ = pipeline(
        src, [step("pair_diff", space=space)], template_image=color
    )
    d = details[0]["report"]
    assert not np.any(out) and d["mae"] == d["mse"] == d["rmse"] == 0
    assert d["psnr_db"] is None
    json.dumps(d, allow_nan=False)


@pytest.mark.parametrize("model", ["单应", "仿射"])
@pytest.mark.parametrize("identical", [False, True])
def test_registration_fractional_overlap(monkeypatch, model, identical):
    """Half-pixel translation: only three complete interpolation footprints per row."""
    import pair_ops

    matrix = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    old = dict(candidates=7, rmse_px=0.25, matrix=matrix.tolist())
    monkeypatch.setattr(pair_ops, "correspond", lambda *args: (matrix, old.copy()))
    source = np.array([[0, 20, 40, 60], [20, 40, 60, 80]], dtype=np.uint8)
    reference = np.array([[255, 10, 30, 50, 255], [255, 30, 50, 70, 255]], np.uint8)
    if not identical:
        reference[0, 1:4] = [255, 10, 130]
    mask = np.tile(np.array([0, 255, 255, 255, 0], np.uint8), (2, 1))
    aligned = np.array([[0, 10, 30, 50, 0], [0, 30, 50, 70, 0]], np.uint8)
    diff = np.zeros_like(aligned)
    if not identical:
        diff[0, 1:4] = [245, 20, 80]
    blend = np.rint((aligned.astype(float) + reference) / 2).astype(np.uint8)
    blend[mask == 0] = 0
    mse = 0 if identical else (245**2 + 20**2 + 80**2) / 6
    for view, expected in [
        ("配准图", aligned),
        ("有效掩码", mask),
        ("重叠差异", diff),
        ("重叠叠加", np.repeat(blend[:, :, None], 3, axis=2)),
    ]:
        out, d = pair_ops.register_pair(
            source, "SIFT", 30, "比值", 0.75, model, 3, view, template_image=reference
        )
        assert png(out) == png(expected)
        assert {k: d[k] for k in old} == old
        assert d["coverage"] == 6 / 10 and d["valid_pixels"] == 6
        assert d["mae_gray"] == (0 if identical else 345 / 6)
        assert d["mse_gray"] == pytest.approx(mse)
        assert d["rmse_gray"] == pytest.approx(np.sqrt(mse))
        if identical:
            assert d["psnr_gray_db"] is None
        else:
            assert d["psnr_gray_db"] == pytest.approx(10 * np.log10(255**2 / mse))
        json.dumps(d, allow_nan=False)

    matrix[0, 2] = 20
    with pytest.raises(ValueError, match="没有有效重叠区域"):
        pair_ops.register_pair(
            source,
            "SIFT",
            30,
            "比值",
            0.75,
            model,
            3,
            "配准图",
            template_image=reference,
        )
