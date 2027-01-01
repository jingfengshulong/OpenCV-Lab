"""Quantitative Hough circle records preserve the original overlay and cap."""

import cv2
import numpy as np

from engine import run

PARAMS = dict(min_r=24, max_r=56, spacing=70, edge=60, votes=20)
DETAIL_LIMIT = 300


def measure(a, **params):
    report = {}
    out = run(a, "circles", {**PARAMS, **params}, report=report)
    return out, report


def overlay(a, detections):
    out = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a.copy()
    if detections is not None:
        for x, y, r in np.rint(detections[0, :DETAIL_LIMIT]).astype(int):
            cv2.circle(out, (x, y), r, (80, 250, 55), 2, cv2.LINE_AA)
            cv2.circle(out, (x, y), 3, (30, 35, 255), -1)
    return out


def test_synthetic_circles():
    source = np.zeros((240, 320), np.uint8)
    known = [(70, 85, 31), (225, 155, 46)]
    for x, y, r in known:
        cv2.circle(source, (x, y), r, 255, -1)
    p = PARAMS
    native = cv2.HoughCircles(
        cv2.medianBlur(source, 5),
        cv2.HOUGH_GRADIENT,
        1.5,
        p["spacing"],
        param1=p["edge"],
        param2=p["votes"],
        minRadius=p["min_r"],
        maxRadius=p["max_r"],
    )
    out, report = measure(source)
    assert report["input_wh"] == [320, 240]
    assert report["detected_count"] == report["drawn_count"] == 2
    assert not report["truncated"] and report["detail_limit"] == DETAIL_LIMIT
    records = report["circles"]
    np.testing.assert_array_equal(out, overlay(source, native))
    for rec, raw in zip(
        records, sorted(native[0], key=lambda c: (c[1], c[0], c[2])), strict=True
    ):
        np.testing.assert_allclose(
            [*rec["center_xy"], rec["radius_px"]], raw, atol=0.00051
        )
        assert rec["diameter_px"] == round(float(raw[2]) * 2, 3)
        assert [*rec["drawn_center_xy"], rec["drawn_radius_px"]] == np.rint(raw).astype(
            int
        ).tolist()
    for rec, expect in zip(
        sorted(records, key=lambda r: r["center_xy"][0]), known, strict=True
    ):
        assert np.linalg.norm(np.array(rec["center_xy"]) - expect[:2]) < 3
        assert abs(rec["radius_px"] - expect[2]) < 3
    # Same source and parameters: no random record ordering.
    again, r2 = measure(source)
    assert r2 == report
    np.testing.assert_array_equal(again, out)


def test_empty_circles():
    source = np.full((120, 150, 3), (120, 140, 150), np.uint8)
    out, r = measure(source)
    np.testing.assert_array_equal(out, source)
    assert r["circles"] == [] and r["detected_count"] == r["drawn_count"] == 0
    assert not r["truncated"] and r["detail_limit"] == DETAIL_LIMIT


def test_detection_cap_matches_legacy_drawing(monkeypatch):
    # Isolate presentation/record cap from detector's scene-dependent behaviour.
    # Place all centers in separate cells so omitted overlay pixels are obvious.
    grid = np.float32(
        [
            [
                [i % 20 * 25 + 12.5, i // 20 * 25 + 12.5, 4.55 + (i % 2)]
                for i in range(305)
            ]
        ]
    )
    grid[0, :300] = grid[0, :300][::-1]
    monkeypatch.setattr(cv2, "HoughCircles", lambda *args, **kwargs: grid.copy())
    source = np.zeros((420, 505), np.uint8)
    out, r = measure(source)
    assert r["detected_count"] == 305 and r["drawn_count"] == DETAIL_LIMIT
    assert r["truncated"] and r["detail_limit"] == len(r["circles"]) == DETAIL_LIMIT
    np.testing.assert_array_equal(out, overlay(source, grid))
    assert [rec["drawn_center_xy"] for rec in r["circles"]] == np.rint(
        grid[0, :300, :2][::-1]
    ).astype(int).tolist()
    for x, y in np.rint(grid[0, 300:, :2]).astype(int):
        assert not out[y, x].any()
