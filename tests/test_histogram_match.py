"""Discrete quantile oracles independent of OpenCV's LUT and calcHist."""

import cv2
import numpy as np
import pytest

from engine import run


def apply(a, ref, mode="保留色度", strength=100):
    report = {}
    out = run(
        a, "histogram_match", dict(mode=mode, strength=strength), ref, report=report
    )
    return out, report


def gap(a, b):
    return max(abs(np.mean(a <= i) - np.mean(b <= i)) for i in range(256))


def test_nonsquare_mismatched_sizes_ties_and_order():
    # At Fsrc(15)=1/2 choose 80 (first CDF >= 1/2), not 140.
    src = np.uint8([[225, 15], [15, 90]])
    ref = np.uint8([[20, 80, 80, 80, 140, 140, 165, 165]])
    out, d = apply(src, ref)
    assert out.tolist() == [[165, 80], [80, 140]]
    assert d["source_levels"] == 3 and d["reference_levels"] == 4
    assert d["cdf_gap_before"] == gap(src, ref) == 0.5
    assert d["cdf_gap_after"] == gap(out, ref) == 0.125
    assert d["changed_luma_pixels"] == 4


def test_constant_and_partial_mapping():
    src = np.full((5, 7), 19, np.uint8)
    ref = np.uint8([[0, 23, 53, 253]])
    assert np.all(apply(src, ref)[0] == 253)
    assert np.all(apply(ref, src)[0] == 19)
    assert np.all(apply(src, ref, strength=25)[0] == 78)  # half-up: 77.5
    assert np.array_equal(apply(ref, ref.T)[0], ref)


def test_monotone_rank_oracle_nonintegral_ratio():
    src = np.arange(256, dtype=np.uint8)[None, :]
    ref = np.uint8([11, 2, 17, 2, 8, 8, 245])[:, None]
    for strength in [0, 1, 53, 100]:
        out, _ = apply(src, ref, strength=strength)
        # Empirical quantiles via ordered target observations (not binned CDF).
        values = sorted(ref.ravel().tolist())
        expected = [
            (
                strength * values[((i + 1) * len(values) - 1) // 256]
                + (100 - strength) * i
                + 50
            )
            // 100
            for i in range(256)
        ]
        assert out.tolist() == [expected] and expected == sorted(expected)


def test_color_identity_clipping_and_gray_mode():
    a = np.uint8([[[254, 0, 255], [255, 228, 1], [20, 57, 209], [164, 44, 10]]])
    copy = a.copy()
    assert np.array_equal(apply(a, a)[0], a)
    ref = np.full((3, 7), 249, np.uint8)
    assert np.array_equal(apply(a, ref, strength=0)[0], a)
    ycc = cv2.cvtColor(a, cv2.COLOR_BGR2YCrCb)
    ycc[:, :, 0] = 249
    expected = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    actual_y = cv2.cvtColor(expected, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    out, d = apply(a, ref)
    assert np.array_equal(a, copy) and np.array_equal(out, expected)
    assert d["cdf_gap_after"] == gap(actual_y, ref) > 0
    outgray, d = apply(a, ref, mode="灰度")
    assert outgray.shape == (1, 4) and np.all(outgray == 249)
    assert d["cdf_gap_after"] == 0


def test_missing_reference():
    with pytest.raises(ValueError, match="参考图"):
        apply(np.uint8([[4]]), None)
