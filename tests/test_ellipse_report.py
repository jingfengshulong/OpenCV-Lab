"""Quantify fitted ellipses without changing legacy overlays or recipes."""

import cv2
import numpy as np
import pytest

from engine import run

PARAMS = dict(level=127, area=120, limit=12)


def sample():
    a = np.zeros((240, 320), np.uint8)
    cv2.ellipse(a, (90, 100), (48, 25), 30, 0, 360, 255, -1)
    cv2.ellipse(a, (235, 155), (36, 15), 110, 0, 360, 255, -1)
    return a


def measured(a, **kwargs):
    report = {}
    out = run(a, "ellipse_fit", {**PARAMS, **kwargs}, report=report)
    return out, report


@pytest.mark.parametrize("color", [False, True])
def test_estimates_and_old_overlay(color):
    a = sample()
    img = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if color else a
    out, report = measured(img)
    assert (
        report["contour_count"]
        == report["eligible_count"]
        == report["examined_count"]
        == report["drawn_count"]
        == 2
    )
    assert report["rejected_fit_count"] == 0 and not report["truncated"]
    overlay = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    curves = cv2.findContours(a, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    for c, rec, desired in zip(
        sorted(curves, key=cv2.contourArea, reverse=True),
        report["ellipses"],
        [(90, 100, 96, 50, 30), (235, 155, 72, 30, 110)],
        strict=True,
    ):
        e = cv2.fitEllipse(c)
        cv2.drawContours(overlay, [c], -1, (0, 132, 241), 1)
        cv2.ellipse(overlay, e, (188, 230, 22), 2, cv2.LINE_AA)
        assert rec["center_xy"] == list(e[0])
        assert rec["drawn_size_wh"] == list(e[1]) and rec["drawn_angle_deg"] == e[2]
        assert rec["contour_area_px2"] == cv2.contourArea(c) and rec[
            "contour_points"
        ] == len(c)
        assert rec["major_diameter_px"] == max(e[1])
        assert rec["minor_diameter_px"] == min(e[1])
        assert rec["minor_major_ratio"] == min(e[1]) / max(e[1])
        got = (
            *rec["center_xy"],
            rec["major_diameter_px"],
            rec["minor_diameter_px"],
            rec["major_orientation_deg"],
        )
        np.testing.assert_allclose(got, desired, atol=1.2)
    np.testing.assert_array_equal(out, overlay)


def test_cap_and_blank():
    a = sample()
    out, r = measured(a, limit=1)
    assert r["eligible_count"] == 2 and r["examined_count"] == r["drawn_count"] == 1
    assert r["truncated"] and r["detail_limit"] == 1
    assert r["ellipses"][0]["center_xy"][0] < 100
    a = np.zeros((200, 300, 3), np.uint8)
    out, r = measured(a)
    assert r["ellipses"] == [] and r["contour_count"] == 0
    np.testing.assert_array_equal(out, a)


def test_degenerate_candidates_and_holes(monkeypatch):
    a = np.zeros((220, 240), np.uint8)
    cv2.line(a, (5, 5), (100, 5), 255, 1)
    cv2.circle(a, (120, 120), 70, 255, -1)
    cv2.circle(a, (120, 120), 32, 0, -1)
    _, r = measured(a)
    assert r["contour_count"] == 3 and r["eligible_count"] == r["drawn_count"] == 2
    # Equal axes have no defined major-axis direction. A rejected larger fit
    # consumes its attempt slot, but does not paint any geometry.
    bad_then_round = iter(
        [((float("nan"), 20), (30, 20), 10), ((120, 120), (64, 64), 50)]
    )
    monkeypatch.setattr(cv2, "fitEllipse", lambda *args: next(bad_then_round))
    out, r = measured(a, limit=2)
    assert r["examined_count"] == 2 and r["rejected_fit_count"] == 1
    assert r["drawn_count"] == 1 and r["ellipses"][0]["major_orientation_deg"] is None
    assert r["ellipses"][0]["minor_major_ratio"] == 1
    assert np.array_equal(out[50, 120], [255, 255, 255])


@pytest.mark.parametrize(
    "fit", [((20, 20), (0, 20), 0), ((20, 20), (30, 1e6), 0), ((1e10, 20), (30, 20), 0)]
)
def test_invalid_fit_is_not_drawn(monkeypatch, fit):
    a = sample()
    monkeypatch.setattr(cv2, "fitEllipse", lambda *args: fit)
    out, r = measured(a)
    assert r["rejected_fit_count"] == 2 and r["drawn_count"] == 0
    assert r["ellipses"] == []
    np.testing.assert_array_equal(out, cv2.cvtColor(a, cv2.COLOR_GRAY2BGR))


def test_cv_error_is_rejected(monkeypatch):
    def fail(*args):
        raise cv2.error("invalid fit")

    monkeypatch.setattr(cv2, "fitEllipse", fail)
    out, r = measured(sample())
    assert r["rejected_fit_count"] == 2 and r["drawn_count"] == 0
    np.testing.assert_array_equal(out, cv2.cvtColor(sample(), cv2.COLOR_GRAY2BGR))
