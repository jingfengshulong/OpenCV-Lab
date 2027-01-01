"""Line reports must describe exactly the segments sent to the existing overlay."""

import math

import cv2
import numpy as np
import pytest

from engine import run
from operators import OPS

PARAMS = {
    "lines": dict(votes=15, length=20, gap=5),
    "lsd": dict(length=20, angle=22.5, count=150),
}
COLORS = {"lines": (15, 45, 255), "lsd": (190, 55, 255)}


def fixture():
    a = np.zeros((160, 220), np.uint8)
    cv2.line(a, (15, 20), (200, 20), 255, 4)
    cv2.line(a, (20, 55), (100, 135), 255, 4)
    cv2.line(a, (180, 50), (180, 140), 255, 4)
    return a


def native(key, a, params):
    if key == "lines":
        found = cv2.HoughLinesP(
            cv2.Canny(a, 50, 150),
            1,
            np.pi / 180,
            params["votes"],
            minLineLength=params["length"],
            maxLineGap=params["gap"],
        )
        raw = [] if found is None else found.reshape(-1, 4)
        return len(raw), len(raw), raw[:500]
    found = cv2.createLineSegmentDetector(
        cv2.LSD_REFINE_STD, 0.8, 0.6, 2.0, params["angle"]
    ).detect(a)[0]
    if found is None:
        return 0, 0, []
    raw = found.reshape(-1, 4)
    lengths = np.linalg.norm(raw[:, :2] - raw[:, 2:], axis=1)
    selected = [
        raw[i]
        for i in np.argsort(-lengths)[: params["count"]]
        if lengths[i] >= params["length"]
    ]
    return len(raw), int(np.count_nonzero(lengths >= params["length"])), selected


def verify(a, key, params, detected, retained, selected):
    report = {}
    result = run(a, key, params, report=report)
    assert report["input_wh"] == [a.shape[1], a.shape[0]]
    assert report["coordinate_system"] == "pixel_centers_xy_right_down"
    assert report["orientation_convention"] == "clockwise_from_positive_x_mod_180"
    assert report["detected_count"] == detected
    assert report["retained_count"] == retained
    assert report["drawn_count"] == len(selected) == len(report["segments"])
    cap = 500 if key == "lines" else params["count"]
    assert report["detail_limit"] == cap
    assert report["truncated"] == (retained > cap)
    if key == "lsd":
        assert report["filtered_count"] == detected - retained
    expected = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    for rec, raw in zip(report["segments"], selected, strict=True):
        x, y, u, v = np.rint(raw).astype(int)
        cv2.line(expected, (x, y), (u, v), COLORS[key], 2, cv2.LINE_AA)
        assert rec["start_xy"] + rec["end_xy"] == list(raw)
        assert rec["drawn_start_xy"] + rec["drawn_end_xy"] == [x, y, u, v]
        dx, dy = float(raw[2]) - float(raw[0]), float(raw[3]) - float(raw[1])
        assert rec["length_px"] == math.hypot(dx, dy)
        if dx or dy:
            assert 0 <= rec["orientation_deg"] < 180
            assert rec["orientation_deg"] == pytest.approx(
                math.degrees(math.atan2(dy, dx)) % 180
            )
        else:
            assert rec["orientation_deg"] is None
    np.testing.assert_array_equal(result, expected)
    return report


@pytest.mark.parametrize("key", PARAMS)
def test_native_geometry_and_repeatability(key):
    a = fixture()
    params = PARAMS[key]
    expected = native(key, a, params)
    assert expected[0] >= 3
    actual = verify(a, key, params, *expected)
    assert actual == verify(a, key, params, *expected)
    for angle in (0, 45, 90):
        assert any(
            min(
                abs(r["orientation_deg"] - angle),
                180 - abs(r["orientation_deg"] - angle),
            )
            < 5
            for r in actual["segments"]
        )


@pytest.mark.parametrize("key", PARAMS)
def test_empty(key):
    a = np.zeros((30, 40), np.uint8)
    verify(a, key, PARAMS[key], 0, 0, [])


def test_hough_cap_and_order(monkeypatch):
    a = np.zeros((560, 40), np.uint8)
    native = np.int32([[[2, i + 2, 18, i + 2]] for i in range(503)])
    monkeypatch.setattr(cv2, "HoughLinesP", lambda *a, **kw: native)
    verify(a, "lines", PARAMS["lines"], 503, 503, native[:500, 0])


def test_lsd_filter_cap_ties_and_subpixels(monkeypatch):
    a = np.zeros((100, 100), np.uint8)
    raw = np.float32(
        [
            [1.3, 1.4, 6.5, 2.6],  # too short
            [50.4, 20.1, 1.5, 20.1],  # reversed horizontal
            [10.1, 10.1, 50.1, 50.1],
            [50.1, 10.1, 10.1, 50.1],  # equal length, negative slope
            [1.2, 80.1, 35.8, 80.2],
        ]
    )

    class Detector:
        def detect(self, a):
            return raw[:, None, :], None, None, None

    monkeypatch.setattr(cv2, "createLineSegmentDetector", lambda *a, **kw: Detector())
    for cap, minimum in [(2, 20), (5, 20), (5, 100)]:
        params = {**PARAMS["lsd"], "count": cap, "length": minimum}
        verify(a, "lsd", params, *native("lsd", a, params))


def test_registry_measured():
    assert OPS["lines"]["measured"] and OPS["lsd"]["measured"]
