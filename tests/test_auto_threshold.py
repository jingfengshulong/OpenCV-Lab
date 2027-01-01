"""Automatic thresholds: real OpenCV return values, comparisons and mask counts."""

import cv2
import numpy as np
import pytest

from engine import run


@pytest.mark.parametrize("key,threshold", [("otsu", 30), ("triangle", 12)])
@pytest.mark.parametrize("polarity", ["亮", "暗"])
def test_known_histograms(key, threshold, polarity):
    if key == "otsu":
        # First maximizing cut between two occupied gray levels.
        a = np.repeat(np.uint8([30, 200]), [12, 36]).reshape(6, 8)
    else:
        # Peak at 10 and a long tail to 19. OpenCV's triangle cut is 12.
        counts = [200, 35, 20, 12, 9, 6, 4, 3, 2, 1]
        a = np.repeat(np.arange(10, 20, dtype=np.uint8), counts).reshape(4, 73)
    report = {}
    out = run(a, key, {"invert": polarity}, report=report)
    is_white = a > threshold if polarity == "亮" else a <= threshold
    np.testing.assert_array_equal(out, is_white.astype(np.uint8) * 255)
    assert report == {
        "threshold": threshold,
        "foreground_rule": ">" if polarity == "亮" else "<=",
        "foreground_pixels": int(is_white.sum()),
        "total_pixels": a.size,
        "foreground_fraction": is_white.mean(),
        "op": key,
        "params": {"invert": polarity},
    }


@pytest.mark.parametrize(
    "key,method", [("otsu", cv2.THRESH_OTSU), ("triangle", cv2.THRESH_TRIANGLE)]
)
@pytest.mark.parametrize(
    "invert,mode", [("亮", cv2.THRESH_BINARY), ("暗", cv2.THRESH_BINARY_INV)]
)
@pytest.mark.parametrize("value", [0, 1, 255, None])
def test_open_cv_and_color_conversion(key, method, invert, mode, value):
    a = (
        np.random.default_rng(612).integers(0, 256, (43, 74, 3), dtype=np.uint8)
        if value is None
        else np.full((3, 5, 3), value, np.uint8)
    )
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    t, expected = cv2.threshold(g, 0, 255, mode | method)
    r = {}
    got = run(a, key, {"invert": invert}, report=r)
    np.testing.assert_array_equal(got, expected)
    assert r["threshold"] == t and type(r["threshold"]) is int
    assert r["foreground_fraction"] == np.count_nonzero(expected) / g.size
    if value is not None:
        assert r["foreground_fraction"] in (0, 1)


@pytest.mark.parametrize("key", ["otsu", "triangle"])
def test_missing_pixels(key):
    with pytest.raises(ValueError, match="至少一个"):
        run(np.empty((0, 3), np.uint8), key, {"invert": "亮"})
