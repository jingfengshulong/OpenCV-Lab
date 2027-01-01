"""Reference mappings use NumPy floating-point interpolation, independent of integer LUT construction."""

import cv2
import numpy as np
import pytest

from engine import validate
from tone_curve_ops import tone_curve

XS = (0, 64, 128, 192, 255)


def oracle(ys):
    return np.floor(np.interp(np.arange(256), XS, ys) + 0.5).astype(np.uint8)


@pytest.mark.parametrize(
    "ys", [XS, (255, 191, 127, 63, 0), (255, 31, 220, 0, 255), (0, 0, 128, 255, 255)]
)
@pytest.mark.parametrize("mode", ["各通道", "仅亮度 Y"])
def test_every_intensity_gray_and_color(ys, mode):
    gray = np.arange(256, dtype=np.uint8).reshape(16, 16)
    lut = oracle(ys)
    bgr = np.stack((gray, 255 - gray, np.roll(gray, 17)), axis=-1)
    for a in (gray, bgr):
        before = a.copy()
        out, r = tone_curve(a, mode, *ys)
        assert r["lut"] == lut.tolist() and r["output_knots"] == list(ys)
        assert np.array_equal(lut[list(XS)], ys)
        if mode == "仅亮度 Y" and a.ndim == 3 and ys != XS:
            ycc = cv2.cvtColor(a, cv2.COLOR_BGR2YCrCb)
            ycc[:, :, 0] = lut[ycc[:, :, 0]]
            expected = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
        else:
            expected = lut[a]
        np.testing.assert_array_equal(out, expected)
        np.testing.assert_array_equal(a, before)
        assert out.shape == a.shape and not np.shares_memory(out, a)


def test_half_up_and_last_segment_width_and_plateaus():
    a = np.array([[0, 1, 32, 64, 96, 128, 192, 223, 224, 255]], np.uint8)
    out, _ = tone_curve(a, "各通道", 0, 32, 0, 0, 255)
    assert out.tolist() == [[0, 1, 16, 32, 16, 0, 0, 125, 130, 255]]


@pytest.mark.parametrize(
    "edits", [{"y0": -1}, {"y255": 256}, {"y192": 1.5}, {"y64": True}, {"mode": "RGB"}]
)
def test_bounds(edits):
    with pytest.raises(ValueError):
        validate("tone_curve", {"mode": "各通道", **{f"y{x}": x for x in XS}, **edits})
