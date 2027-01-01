import hashlib
import math

import cv2
import numpy as np
import pytest

from engine import run


def measured(a, area=0, count=5, shape="最小包围圆", level=127):
    r = {}
    image = run(
        a, "measure", dict(level=level, area=area, count=count, shape=shape), report=r
    )
    return image, r


def scene():
    a = np.zeros((96, 160), np.uint8)
    a[10:31, 11:42] = 255
    a[14:20, 18:23] = 0  # Not subtracted by RETR_EXTERNAL.
    cv2.fillPoly(a, [np.int32([[80, 50], [80, 62], [96, 50]])], 200)
    return a


@pytest.mark.parametrize(
    "shape,digest",
    [
        (
            "最小包围圆",
            "2c22bbdb43275fc7392331b4448526e837286b6ab1750dbf952856cecf21427d",
        ),
        (
            "等效面积圆",
            "c053c1046f5664d78d5bcf4918171468939aedff9b81294ba266c8ab48de3bf2",
        ),
    ],
)
def test_pre_report_annotated_pixels_and_rectangle(shape, digest):
    out, r = measured(scene(), shape=shape)
    assert hashlib.sha256(out.tobytes()).hexdigest() == digest
    assert r["external_count"] == len(r["contours"]) == 2
    rect = r["contours"][0]
    assert rect["bbox_xywh"] == [11, 10, 31, 21]
    assert rect["centroid_xy"] == rect["enclosing_center_xy"] == [26, 20]
    assert rect["area_px2"] == 600 and rect["perimeter_px"] == 100
    assert rect["enclosing_radius_px"] == pytest.approx(math.hypot(15, 10), abs=2e-4)
    assert rect["solidity"] == 1
    assert rect["circularity"] == pytest.approx(4 * math.pi * 600 / 10000)


def test_triangle_circle_is_not_centroid_and_count_filter():
    a = np.zeros((32, 72), np.uint8)
    for x in (2, 32):
        cv2.fillPoly(a, [np.int32([[x, 2], [x, 14], [x + 12, 2]])], 128)
    _, r = measured(a, area=72, count=1, shape="等效面积圆")
    assert r["external_count"] == 2 and len(r["contours"]) == 1
    t = r["contours"][0]
    x = t["bbox_xywh"][0]
    assert x in (2, 32)
    assert t["centroid_xy"] == [x + 4, 6]
    assert t["enclosing_center_xy"] == [x + 6, 8]
    assert t["enclosing_radius_px"] == pytest.approx(6 * math.sqrt(2), abs=2e-4)
    assert t["perimeter_px"] == pytest.approx(24 + 12 * math.sqrt(2))
    assert t["solidity"] == 1 and t["area_px2"] == 72
    assert measured(a, count=2)[1]["contours"][0] == t
    assert not measured(a, area=73)[1]["contours"]
    assert measured(a, level=128)[1]["external_count"] == 0


def test_only_degenerate_curves_and_empty():
    a = np.zeros((8, 8), np.uint8)
    for total in (0, 2):
        out, r = measured(a)
        assert r["external_count"] == total and r["contours"] == []
        np.testing.assert_array_equal(out, np.repeat(a[:, :, None], 3, axis=2))
        a[1, 2:6] = a[4, 1] = 255


def test_concave_contour_solidity_uses_actual_hull_not_bbox():
    # This convex hull is a 10×10 square minus a 6×6 right triangle.
    a = np.zeros((20, 20), np.uint8)
    cv2.fillPoly(
        a, [np.int32([[2, 2], [12, 2], [12, 6], [6, 6], [6, 12], [2, 12]])], 255
    )
    row = measured(a)[1]["contours"][0]
    # Pixel-center tracing cuts across the one diagonally adjacent corner.
    assert row["area_px2"] == 64.5
    assert row["solidity"] == pytest.approx(64.5 / 82)
