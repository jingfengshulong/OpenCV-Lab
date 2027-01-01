import cv2
import numpy as np
import pytest

from engine import run


def distance(a, metric="L2", level=127):
    report = {}
    image = run(a, "distance_map", {"level": level, "metric": metric}, report=report)
    return image, report


@pytest.mark.parametrize("metric", ["L1", "C", "L2 精确"])
def test_only_in_image_background_counts_and_peak_tie_break(metric):
    a = np.full((7, 11), 160, np.uint8)
    a[3, 5] = 127  # equal to threshold means background
    y, x = np.indices(a.shape)
    dx, dy = np.abs(x - 5), np.abs(y - 3)
    real = {"L1": dx + dy, "C": np.maximum(dx, dy), "L2 精确": np.hypot(dx, dy)}[metric]
    image, r = distance(a, metric)
    assert r["foreground_pixels"] == 76 and r["background_pixels"] == 1
    assert r["peak_xy"] == [0, 0]
    assert r["max_distance_px"] == pytest.approx(real.max(), abs=1e-5)
    assert r["mean_distance_px"] == pytest.approx(real.sum() / 76, abs=1e-5)
    assert image[3, 5] == 0 and image[0, 0] == 255


@pytest.mark.parametrize(
    "metric,flag", [("L1", cv2.DIST_L1), ("L2", cv2.DIST_L2), ("C", cv2.DIST_C)]
)
def test_old_preview_is_byte_identical(metric, flag):
    a = np.random.default_rng(4).integers(0, 256, (81, 51, 3), dtype=np.uint8)
    mask = cv2.threshold(
        cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 86, 255, cv2.THRESH_BINARY
    )[1]
    old = cv2.distanceTransform(mask, flag, 5)
    out, _ = distance(a, metric, 86)
    np.testing.assert_array_equal(
        out, cv2.normalize(old, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    )


def test_approximate_and_exact_are_not_aliases():
    a = np.full((2, 8), 255, np.uint8)
    a[0, 0] = 0
    assert abs(distance(a)[1]["max_distance_px"] - np.hypot(1, 7)) > 0.01
    assert distance(a, "L2 精确")[1]["max_distance_px"] == pytest.approx(np.hypot(1, 7))


def test_empty_and_one_foreground():
    a = np.zeros((3, 4), np.uint8)
    out, r = distance(a)
    assert (
        not out.any() and r["foreground_pixels"] == 0 and r["background_pixels"] == 12
    )
    assert r["max_distance_px"] is r["mean_distance_px"] is r["peak_xy"] is None
    a[2, 0] = 255
    out, r = distance(a)
    np.testing.assert_array_equal(out, a)
    assert r["peak_xy"] == [0, 2] and r["max_distance_px"] == r["mean_distance_px"] == 1
    for shape in [(1, 1), (3, 4)]:
        with pytest.raises(ValueError, match="背景.*提高灰度阈值"):
            distance(np.full(shape, 255, np.uint8))
