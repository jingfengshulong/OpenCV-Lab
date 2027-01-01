"""Independent pixel truth: signed correlation, border samples, row halos and rounding."""

import cv2
import numpy as np
import pytest

from engine import run, script
from operators import OPS


def apply(a, weights=None, **updates):
    params = {p["key"]: p["default"] for p in OPS["custom_filter"]["params"]}
    if weights is not None:
        for r, row in enumerate(weights, 1):
            for c, v in enumerate(row, 1):
                params[f"w{r}{c}"] = v
    report = {}
    out = run(a, "custom_filter", {**params, **updates}, report=report)
    return out, report


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("display", ["直接截断", "取绝对值", "零位居中"])
@pytest.mark.parametrize(
    "border,mode",
    [("镜像（不重复边缘）", "reflect"), ("复制边缘", "edge"), ("常量零", "constant")],
)
def test_neighborhood_math_across_strip_boundaries(channels, display, border, mode):
    a = np.random.default_rng(82).integers(256, size=(257, 7, channels), dtype=np.uint8)
    src = a[:, :, 0] if channels == 1 else a
    before = src.copy()
    weights = [[-1.25, 0, 2], [0.5, 1, 0], [0, -1, 0.25]]
    expected_kernel = np.array(weights) / 2
    # No OpenCV calls: correlate as written, not a flipped convolution.
    pad = np.pad(a.astype(float), ((1, 1), (1, 1), (0, 0)), mode=mode)
    raw = (
        sum(
            expected_kernel[r, c] * pad[r : r + 257, c : c + 7]
            for r in range(3)
            for c in range(3)
        )
        - 17
    )
    intended = {"直接截断": raw, "取绝对值": abs(raw), "零位居中": raw + 128}[display]
    expected = np.clip(np.rint(intended), 0, 255).astype(np.uint8)
    out, report = apply(
        src, weights, divisor=2, delta=-17, display=display, border=border
    )
    assert np.array_equal(out, expected[:, :, 0] if channels == 1 else expected)
    assert np.array_equal(before, src) and out.dtype == np.uint8
    assert report["kernel"] == expected_kernel.tolist()
    assert report["operation"] == "correlation" and report["ddepth"] == "CV_32F"
    assert report["anchor_xy"] == [1, 1] and report["raw_range"] == [
        raw.min(),
        raw.max(),
    ]


def test_asymmetric_default_and_sign():
    a = np.uint8([[0, 20, 80, 120, 50]])
    out, d = apply(a)
    assert out.tolist() == [[128, 208, 228, 98, 128]]
    assert d["raw_range"] == [-30, 100]


def test_single_pixel_borders_and_divisor():
    a = np.uint8([[90]])
    for mode in ["复制边缘", "镜像（不重复边缘）", "常量零"]:
        out, _ = apply(a, [[1, 1, 1]] * 3, divisor=9, display="直接截断", border=mode)
        assert out.item() == (10 if mode == "常量零" else 90)


def test_zero_kernel_rounding_and_saturation():
    a = np.uint8([[1, 3, 5, 7, 255]])
    out, d = apply(a, [[0, 0, 0]] * 3, delta=-255, display="取绝对值")
    assert out.tolist() == [[255] * 5] and d["raw_range"] == [-255, -255]
    out, _ = apply(a, [[0, 0, 0], [0, 0.5, 0], [0, 0, 0]], display="直接截断")
    assert out.tolist() == [[0, 2, 2, 4, 128]]


def test_scratch_height_is_bounded(monkeypatch):
    real = cv2.filter2D
    heights = []

    def capture(region, *args, **kwargs):
        heights.append(region.shape[0])
        return real(region, *args, **kwargs)

    monkeypatch.setattr(cv2, "filter2D", capture)
    out, d = apply(np.zeros((4096, 3), np.uint8))
    assert heights and max(heights) <= 130 and len(heights) == 32
    assert np.all(out == 128) and d["raw_range"] == [0, 0]
    with pytest.raises(ValueError, match="4096"):
        apply(np.zeros((4097, 3), np.uint8))
    assert len(heights) == 32


def apply5(src, weights=None, **updates):
    p = {item["key"]: item["default"] for item in OPS["custom_filter5"]["params"]}
    if weights is not None:
        p.update(
            {f"w{r + 1}{c + 1}": float(v) for (r, c), v in np.ndenumerate(weights)}
        )
    report = {}
    return run(src, "custom_filter5", {**p, **updates}, report=report), report


@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (129, 2), (130, 7), (257, 11, 3)])
@pytest.mark.parametrize(
    "border,mode",
    [("常量零", "constant"), ("复制边缘", "edge"), ("镜像（不重复边缘）", "reflect")],
)
@pytest.mark.parametrize("display", ["直接截断", "取绝对值", "零位居中"])
def test_five_by_five_manual_correlation(shape, border, mode, display):
    src = np.random.default_rng(583).integers(256, size=shape, dtype=np.uint8)
    # Asymmetric signed corner and edge weights detect accidental flipping or a one-row halo.
    weights = np.zeros((5, 5))
    weights[0, 4], weights[4, 1], weights[2, 3], weights[2, 2] = -1.5, 2, -0.5, 1
    pad = np.pad(
        src.astype(float), [(2, 2), (2, 2)] + [(0, 0)] * (src.ndim - 2), mode=mode
    )
    h, w = shape[:2]
    raw = 3 + sum(
        v / 2 * pad[r : r + h, c : c + w] for (r, c), v in np.ndenumerate(weights)
    )
    expected = {"直接截断": raw, "取绝对值": abs(raw), "零位居中": raw + 128}[display]
    out, d = apply5(src, weights, border=border, display=display, divisor=2, delta=3)
    np.testing.assert_array_equal(out, np.rint(expected).clip(0, 255).astype(np.uint8))
    assert d["raw_range"] == [raw.min(), raw.max()] and d["anchor_xy"] == [2, 2]
    np.testing.assert_array_equal(d["kernel"], weights / 2)


def test_five_by_five_impulse_and_default_binomial():
    src = np.zeros((7, 7), np.uint8)
    src[3, 3] = 255
    out, d = apply5(src)
    weights = np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1])
    expected = np.zeros_like(src)
    expected[1:6, 1:6] = np.rint(weights * (255 / 256))
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(d["kernel"], weights / 256)


def test_mixed_legacy_and_wide_kernel_script_deduplicates_helper():
    src = np.random.default_rng(48).integers(256, size=(131, 19, 3), dtype=np.uint8)
    steps, expected, reports = [], src, {}
    for i, key in enumerate(("custom_filter", "custom_filter5", "custom_filter"), 1):
        params = {p["key"]: p["default"] for p in OPS[key]["params"]}
        steps.append({"op": key, "enabled": True, "params": params})
        reports[str(i)] = {}
        expected = run(expected, key, params, report=reports[str(i)])
    source = script(steps)
    assert source.count("def correlate_square(") == 1
    ns = {"__name__": "test"}
    exec(source, ns)
    pixels, actual, mask = ns["process_outputs"](src)
    np.testing.assert_array_equal(pixels, expected)
    assert actual == reports and mask is None
