import json

import cv2
import numpy as np
import pytest

from engine import run
from sample import chessboard


def measure(a, **updates):
    r = {}
    out = run(
        a,
        "chessboard_corners",
        dict(cols=9, rows=6, refine="亚像素") | updates,
        report=r,
    )
    json.dumps(r, allow_nan=False)
    assert out.shape == (*a.shape[:2], 3)
    assert r["detected_corners"] == len(r["corners_xy"])
    return out, r


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("rotation", [0, 1, 2])
@pytest.mark.parametrize("refine", ["原生检测", "亚像素"])
def test_complete_native_and_order(color, rotation, refine):
    a = np.rot90(chessboard(), rotation).copy()
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    if not color:
        a = g.copy()
    out, r = measure(a, refine=refine)
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    found, native = cv2.findChessboardCorners(g, (9, 6), flags)
    assert found and r["found"] and r["detected_corners"] == 54
    assert r["pattern_inner_cols_rows"] == [9, 6]
    if refine == "亚像素":
        native = cv2.cornerSubPix(
            g,
            native.copy(),
            (3, 3),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
        )
        assert r["refinement"] == "subpixel"
    else:
        assert r["refinement"] == "native"
    np.testing.assert_array_equal(r["corners_xy"], native[:, 0])
    coords = np.asarray(r["corners_xy"]).reshape(6, 9, 2)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(coords, axis=1), axis=2), 48, atol=0.1
    )
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(coords, axis=0), axis=2), 48, atol=0.1
    )
    expected = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if not color else a.copy()
    cv2.drawChessboardCorners(expected, (9, 6), native, True)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize(
    "a,updates,status",
    [
        (np.zeros((70, 90), np.uint8), {}, "not_found"),
        (np.full((71, 91, 3), 220, np.uint8), {}, "not_found"),
        (np.zeros((3, 12), np.uint8), {}, "image_too_small"),
        (chessboard(), {"cols": 10, "rows": 7}, "not_found"),
    ],
)
def test_no_detection_is_not_annotation(a, updates, status):
    out, r = measure(a, **updates)
    assert not r["found"] and r["status"] == status
    assert r["detected_corners"] == 0 and r["corners_xy"] == []
    assert r["refinement"] == "not_available"
    np.testing.assert_array_equal(
        out, cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a
    )


def test_partial_native_is_discarded_and_boundary_refine_skipped(monkeypatch):
    a = np.zeros((40, 50), np.uint8)
    a[5:10, 5:10] = 255
    p = np.array([[[x, y]] for y in range(1, 7) for x in range(1, 10)], np.float32)
    monkeypatch.setattr(cv2, "findChessboardCorners", lambda *args: (False, p))
    _, r = measure(a)
    assert not r["found"] and r["corners_xy"] == []
    monkeypatch.setattr(cv2, "findChessboardCorners", lambda *args: (True, p))
    _, r = measure(a)
    assert r["found"] and r["refinement"] == "skipped_boundary"
    np.testing.assert_array_equal(r["corners_xy"], p[:, 0])
    malformed = p.copy()
    malformed[0, 0, 0] = np.nan
    monkeypatch.setattr(cv2, "findChessboardCorners", lambda *args: (True, malformed))
    _, r = measure(a)
    assert not r["found"] and r["status"] == "invalid_detection"


def test_caps():
    with pytest.raises(ValueError, match="100 万"):
        measure(np.broadcast_to(np.uint8(0), (1001, 1000)))
    with pytest.raises(ValueError):
        measure(np.zeros((25, 25), np.uint8), cols=16)
