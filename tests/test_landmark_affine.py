"""Independent pixel truth for manual input-to-reference affine registration."""

import json

import cv2
import numpy as np
import pytest

from engine import advance_annotation, export, run
from operators import OPS

KEY = "landmark_affine"
DEFAULTS = {p["key"]: p["default"] for p in OPS[KEY]["params"]}


def coordinates(src, dst, a, b):
    return {
        **DEFAULTS,
        **{
            f"{key}{i}": round(value * 100 / (size - 1), 4)
            for i, (p, q) in enumerate(zip(src, dst, strict=True), 1)
            for key, value, size in zip(
                "xyuv", p + q, a.shape[1::-1] + b.shape[1::-1], strict=True
            )
        },
    }


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("interp", ["线性", "最近邻"])
def test_shear_translate(color, interp):
    # x' = x + y + 3, y' = y - 2, a black border, differing canvases.
    a = np.arange(13 * 21, dtype=np.uint8).reshape(13, 21)
    if color:
        a = np.stack([a, 255 - a, a // 2], axis=2)
    b = np.full((17, 41), 173, np.uint8)
    expected = np.zeros((17, 41) + a.shape[2:], np.uint8)
    for y in range(2, 13):
        expected[y - 2, y + 3 : y + 24] = a[y]
    src = [(0, 2), (20, 2), (0, 12)]
    dst = [(5, 0), (25, 0), (15, 10)]
    params = {**coordinates(src, dst, a, b), "interp": interp}
    report = {}
    out = run(a, KEY, params, b, report=report)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_allclose(
        report["matrix"], [[1, 1, 3], [0, 1, -2], [0, 0, 1]], atol=1e-10
    )
    assert report["matrix_direction"] == "input_to_reference"
    assert report["rmse_px"] < 1e-10 and max(report["residuals_px"]) < 1e-10
    assert not report["mirrored"]
    assert report["input_size"] == [21, 13] and report["reference_size"] == [41, 17]
    np.testing.assert_array_equal(report["input_points"], src)
    np.testing.assert_array_equal(report["reference_points"], dst)
    ns = {"__name__": "check"}
    exec(export(KEY, params), ns)
    # Reference intensities must not influence a manual fit.
    replay, reports = ns["process_data"](a, b)
    np.testing.assert_array_equal(replay, expected)
    assert reports == {"1": report}
    replay, changed = ns["process_data"](a, 255 - b)
    np.testing.assert_array_equal(replay, expected)
    assert changed["1"]["matrix"] == report["matrix"]
    assert changed["1"]["mae_gray"] != report["mae_gray"]
    json.dumps(reports, allow_nan=False)


def test_mirror_and_half_pixel_rounding():
    a = np.arange(80, dtype=np.uint8).reshape(8, 10)
    params = coordinates([(0, 0), (9, 0), (5, 7)], [(9, 0), (0, 0), (4, 7)], a, a)
    params["x3"] = 50
    report = {}
    assert np.array_equal(run(a, KEY, params, a, report=report), a[:, ::-1])
    assert report["mirrored"] and report["input_points"][2] == [5, 7]


def test_nearest_keeps_labels():
    a = np.uint8([[0, 255], [255, 0]])
    b = np.zeros((5, 5), np.uint8)
    params = coordinates([(0, 0), (1, 0), (0, 1)], [(0, 0), (4, 0), (0, 4)], a, b)
    assert run(a, KEY, params, b)[2, 2] == 128
    assert set(np.unique(run(a, KEY, {**params, "interp": "最近邻"}, b))) == {0, 255}


@pytest.mark.parametrize("side", ["input", "reference"])
@pytest.mark.parametrize(
    "bad",
    [
        [(0, 0), (0, 0), (50, 30)],
        [(0, 0), (1, 1), (20, 20)],
        [(0, 0), (2000, 0), (1000, 1)],
    ],
)
def test_reject_degenerate(side, bad):
    a = np.zeros((51, 2001), np.uint8)
    good = [(0, 0), (500, 0), (0, 50)]
    inp = side == "input"
    params = coordinates(bad if inp else good, good if inp else bad, a, a)
    with pytest.raises(ValueError, match="输入图" if inp else "参考图"):
        run(a, KEY, params, a)


def test_size_reference_and_annotation_guards():
    a = np.zeros((100, 100), np.uint8)
    with pytest.raises(ValueError, match="参考图"):
        run(a, KEY, DEFAULTS)
    with pytest.raises(ValueError, match="标记图"):
        advance_annotation("orb", KEY, {})
    for b in [a[:1], np.zeros((3, 4097), np.uint8), np.zeros((2049, 2048), np.uint8)]:
        for src, dst in [(a, b), (b, a)]:
            with pytest.raises(ValueError, match="宽高"):
                run(src, KEY, DEFAULTS, dst)
    for p, q in [(a, a[:2, :2]), (a[:2, :2], a)]:
        params = coordinates([(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0), (0, 1)], p, q)
        params.update(x2=100, y3=100, u2=100, v3=100)
        # 99:1 stays within the explicit 128x resampling guard.
        assert run(p, KEY, params, q).shape == q.shape
        big = np.zeros((201, 201), np.uint8)
        with pytest.raises(ValueError, match="缩放"):
            run(big if p is a else p, KEY, params, big if q is a else q)


def test_flange_demo_matches_rotation():
    from sample import flange

    a = flange()
    b = cv2.rotate(a, cv2.ROTATE_90_CLOCKWISE)
    np.testing.assert_array_equal(run(a, KEY, DEFAULTS, b), b)


@pytest.mark.parametrize("interp", ["线性", "最近邻"])
def test_partial_interpolation_support_and_black_pixels(interp):
    # Forward x'=2x+1. Left edge samples x=-0.5. Nearest selects 0
    # there, whereas bilinear uses a zero-border tap and must exclude it.
    a = np.tile(np.uint8([80, 40, 0, 120, 16]), (4, 1))
    b = np.tile(np.arange(12, dtype=np.uint8), (4, 1))
    params = coordinates([(0, 0), (4, 0), (0, 3)], [(1, 0), (9, 0), (1, 3)], a, b)
    report = {}
    out = run(a, KEY, {**params, "interp": interp}, b, report=report)
    if interp == "线性":
        row, valid = [40, 80, 60, 40, 20, 0, 60, 120, 68, 16, 8, 0], slice(1, 10)
    else:
        row, valid = [80, 80, 40, 40, 0, 0, 120, 120, 16, 16, 0, 0], slice(0, 10)
    np.testing.assert_array_equal(out, np.tile(row, (4, 1)))
    err = np.asarray(row)[valid] - np.arange(12)[valid]
    assert report["valid_pixels"] == err.size * 4
    assert report["coverage"] == pytest.approx(err.size / 12)
    mse = np.mean(err**2)
    for field, expected in [
        ("mae_gray", np.abs(err).mean()),
        ("mse_gray", mse),
        ("rmse_gray", np.sqrt(mse)),
        ("psnr_gray_db", 10 * np.log10(255**2 / mse)),
    ]:
        assert report[field] == pytest.approx(expected)
