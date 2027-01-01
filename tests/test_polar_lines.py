"""Polar geometry and resource bounds are independent of segment reports."""

import math

import cv2
import numpy as np
import pytest

from engine import run
from standard_ops import clip_polar_line

PARAMS = dict(rho_step=1, theta_step=1, votes=55, maximum=50)


def simulate():
    a = np.zeros((240, 320), np.uint8)
    cv2.line(a, (25, 40), (300, 40), 255, 2)
    cv2.line(a, (60, 65), (60, 225), 255, 2)
    cv2.line(a, (125, 70), (275, 220), 255, 2)
    return a


def measure(a, **kwargs):
    report = {}
    out = run(a, "polar_lines", {**PARAMS, **kwargs}, report=report)
    return out, report


@pytest.mark.parametrize("color", [False, True])
def test_known_lines_against_native(color):
    a = simulate()
    if color:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    out, report = measure(a)
    peaks = cv2.HoughLines(cv2.Canny(simulate(), 50, 150), 1, math.pi / 180, 55)
    assert report["detected_count"] == len(peaks)
    records = report["polar_lines"]
    assert report["examined_count"] == report["drawn_count"] == len(records)
    assert "segments" not in report
    by_polar = [(r["rho_px"], r["normal_angle_deg"]) for r in records]
    assert any(abs(rho - 60) < 2.5 and abs(theta) < 0.1 for rho, theta in by_polar)
    assert any(abs(rho - 40) < 2.5 and abs(theta - 90) < 0.1 for rho, theta in by_polar)
    assert any(
        abs(rho + 55 / math.sqrt(2)) < 3 and abs(theta - 135) < 0.1
        for rho, theta in by_polar
    )
    overlay = cv2.cvtColor(simulate(), cv2.COLOR_GRAY2BGR)
    for rec, raw in zip(records, peaks[:50, 0], strict=True):
        rho, theta = raw
        assert rec["rho_px"] == rho and rec["normal_angle_rad"] == theta
        endpoints = [rec["drawn_start_xy"], rec["drawn_end_xy"]]
        for x, y in endpoints:
            assert 0 <= x < 320 and 0 <= y < 240
            assert x in (0, 319) or y in (0, 239)
            # Integer clipping can add up to sqrt(.5^2+.5^2) error.
            assert abs(x * math.cos(theta) + y * math.sin(theta) - rho) < 0.71
        cv2.line(
            overlay,
            tuple(endpoints[0]),
            tuple(endpoints[1]),
            (15, 45, 255),
            2,
            cv2.LINE_AA,
        )
    np.testing.assert_array_equal(out, overlay)


def test_coarser_quantization_matches_native():
    a = simulate()
    _, report = measure(a, rho_step=2, theta_step=3, maximum=10)
    native = cv2.HoughLines(cv2.Canny(a, 50, 150), 2, math.radians(3), 55)
    assert report["detected_count"] == len(native)
    assert report["examined_count"] == min(10, len(native))
    np.testing.assert_array_equal(
        [(r["rho_px"], r["normal_angle_rad"]) for r in report["polar_lines"]],
        native[:10, 0],
    )


@pytest.mark.parametrize(
    "rho,theta,w,h,ends",
    [
        (10, 0, 20, 30, [[10, 0], [10, 29]]),
        (5, math.pi / 2, 20, 30, [[19, 5], [0, 5]]),
        (0, 3 * math.pi / 4, 20, 30, [[19, 19], [0, 0]]),
        (20, 0, 20, 30, None),
        (-1, 0, 20, 30, None),
        (0, 0, 1, 3, [[0, 0], [0, 2]]),
    ],
)
def test_rectangle_clipping(rho, theta, w, h, ends):
    assert clip_polar_line(rho, theta, w, h) == ends


def test_cap_empty_and_quantized_outside(monkeypatch):
    blank = np.zeros((20, 30), np.uint8)
    out, report = measure(blank)
    assert (
        report["detected_count"]
        == report["examined_count"]
        == report["drawn_count"]
        == 0
    )
    assert report["polar_lines"] == [] and not report["truncated"] and not out.any()

    peaks = np.float32([[[10, 0]], [[31, 0]], [[18, 0]], [[20, 0]]])
    monkeypatch.setattr(cv2, "HoughLines", lambda *args: peaks)
    out, report = measure(blank, maximum=3)
    assert report["detected_count"] == 4 and report["examined_count"] == 3
    assert report["detail_limit"] == 3 and report["truncated"]
    assert report["drawn_count"] == 2
    assert report["polar_lines"][1]["drawn_start_xy"] is None
    assert report["polar_lines"][1]["drawn_end_xy"] is None
    assert not out[:, 24:].any()


def test_resource_limits(monkeypatch):
    with pytest.raises(ValueError, match="150 万"):
        measure(np.zeros((1500, 1100), np.uint8))
    with pytest.raises(ValueError, match="累加器"):
        measure(np.zeros((2, 20000), np.uint8))
    monkeypatch.setattr(cv2, "Canny", lambda *a: np.full((400, 400), 255, np.uint8))
    with pytest.raises(ValueError, match="边缘过密"):
        measure(np.zeros((400, 400), np.uint8))
