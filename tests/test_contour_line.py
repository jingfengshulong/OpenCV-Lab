import json
import math

import cv2
import numpy as np
import pytest

from engine import run


def fit(a, **updates):
    report = {}
    out = run(
        a,
        "contour_line",
        dict(level=127, polarity="亮前景", loss="Huber", point_cap=512) | updates,
        report=report,
    )
    json.dumps(report, allow_nan=False)
    return out, report


@pytest.mark.parametrize("loss", ["L2", "L1", "Huber"])
@pytest.mark.parametrize(
    "angle,ends,color",
    [
        (0, ((0, 0), (65, 0)), False),
        (90, ((13, 8), (13, 70)), True),
        (45, ((7, 8), (60, 61)), True),
        (135, ((10, 65), (66, 9)), False),
    ],
)
def test_known_lines(loss, angle, ends, color):
    a = np.zeros((80, 85), np.uint8)
    cv2.line(a, *ends, 255, 1)
    a[75, 80] = 255
    if color:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    out, r = fit(a, loss=loss)
    assert r["component_count"] == 2 and r["status"] == "ok"
    assert r["angle_deg"] == pytest.approx(angle, abs=1e-3)
    assert r["mean_abs_distance_px"] < 1e-4
    assert math.hypot(*r["unit_direction_xy"]) == pytest.approx(1)
    assert out.shape == (80, 85, 3)
    px, py = r["point_xy"]
    vx, vy = r["unit_direction_xy"]
    for x, y in r["clipped_endpoints_xy"]:
        assert x in (0, 84) or y in (0, 79)
        assert abs((x - px) * vy - (y - py) * vx) < 0.71


def test_sampling_tie_holes_and_polarity():
    a = np.full((120, 240), 200, np.uint8)
    for x in (10, 130):
        cv2.rectangle(a, (x, 20), (x + 90, 32), 127, -1)
        a[25:27, x + 20 : x + 40] = 200
    out, r = fit(a, polarity="暗前景", point_cap=8, loss="L2")
    assert r["status"] == "ok"
    assert r["component_count"] == 2
    assert r["selected_pixels"] == 91 * 13 - 2 * 20
    assert r["contour_points"] == 2 * (90 + 12)
    assert r["used_points"] == 8 and r["point_xy"][0] < 100
    _, rep = fit(a, polarity="暗前景", point_cap=8, loss="L2")
    assert r == rep
    assert out.shape == (120, 240, 3)


def test_no_fit_and_caps(monkeypatch):
    for status, arr in [
        ("empty", np.zeros((13, 15), np.uint8)),
        ("all_foreground", np.full((13, 15), 255, np.uint8)),
        ("insufficient_points", np.uint8([[0, 255]])),
    ]:
        o, r = fit(arr)
        assert r["status"] == status
        np.testing.assert_array_equal(cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR), o)
        assert r["angle_deg"] is r["point_xy"] is r["mean_abs_distance_px"] is None
    a = np.uint8([[0, 255, 255, 0]])
    with pytest.raises(ValueError):
        fit(a, point_cap=2049)
    with pytest.raises(ValueError, match="150 万"):
        fit(np.broadcast_to(np.uint8(1), (1501, 1000)))
    monkeypatch.setattr(cv2, "fitLine", lambda *args: np.array([np.nan, 1, 1, 1]))
    _, r = fit(a)
    assert r["status"] == "invalid_fit" and r["clipped_endpoints_xy"] is None


def test_robust_loss_on_a_thin_spur():
    # Same foreground, outlier, and boundary sample; only the loss changes.
    a = np.zeros((100, 160), np.uint8)
    cv2.rectangle(a, (10, 60), (135, 64), 255, -1)
    cv2.line(a, (123, 60), (123, 22), 255, 1)
    departures = []
    for loss in ["L2", "Huber", "L1"]:
        _, r = fit(a, loss=loss)
        angle = r["angle_deg"]
        departures.append(min(angle, 180 - angle))
        contour = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
        vx, vy = r["unit_direction_xy"]
        px, py = r["point_xy"]
        xx, yy = contour.reshape(-1, 2).T
        expected = np.mean(np.abs((xx - px) * vy - (yy - py) * vx))
        assert r["mean_abs_distance_px"] == pytest.approx(expected)
    assert departures[0] > 5 and max(departures[1:]) < 4
