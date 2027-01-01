import json

import cv2
import numpy as np
import pytest

from engine import run


def measure(a, **updates):
    report = {}
    out = run(
        a,
        "morph_prominence",
        dict(mode="亮峰 H-dome", height=64, connect="8 邻域", limit=256) | updates,
        report=report,
    )
    assert out.shape == a.shape[:2] and out.dtype == np.uint8
    json.dumps(report, allow_nan=False)
    return out, report


def reference(mask, height, connect, limit):
    """Max-min-path iteration independent of OpenCV's morphology/reconstruction."""
    h, w = mask.shape
    marker = np.maximum(mask.astype(int) - height, 0)
    neighbors = ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0))
    if connect == "8 邻域":
        neighbors += ((1, 1), (-1, 1), (1, -1), (-1, -1))
    for count in range(1, limit + 1):
        nxt = np.array(
            [
                [
                    min(
                        int(mask[y, x]),
                        max(
                            marker[y + dy, x + dx]
                            for dy, dx in neighbors
                            if 0 <= y + dy < h and 0 <= x + dx < w
                        ),
                    )
                    for x in range(w)
                ]
                for y in range(h)
            ]
        )
        changed = np.count_nonzero(nxt != marker)
        marker = nxt
        if not changed:
            break
    return mask.astype(int) - marker, count, changed


@pytest.mark.parametrize("mode", ["亮峰 H-dome", "暗谷 H-basin"])
@pytest.mark.parametrize("connect", ["4 邻域", "8 邻域"])
@pytest.mark.parametrize("height", [1, 64, 255])
@pytest.mark.parametrize("color", [False, True])
def test_reference(mode, connect, height, color):
    a = np.uint8(
        [[0, 40, 5, 60], [70, 80, 80, 128], [255, 90, 140, 60], [5, 35, 100, 90]]
    )
    if color:
        a = np.stack((a, a // 2, 255 - a), axis=-1)
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    else:
        g = a
    mask = 255 - g if mode == "暗谷 H-basin" else g
    expected, count, changed = reference(mask, height, connect, 256)
    actual, r = measure(a, mode=mode, height=height, connect=connect)
    np.testing.assert_array_equal(actual, expected)
    assert r["converged"] and r["last_changed_pixels"] == changed == 0
    assert r["performed_iterations"] == count
    assert r["nonzero_pixels"] == np.count_nonzero(expected)
    assert r["full_height_pixels"] == np.count_nonzero(expected == height)
    assert r["max_residual"] == expected.max()
    assert r["mean_residual"] == expected.mean()


def test_hand_known_peak_and_plateau():
    # Saddle 100 connects a shallow peak (110) to a high peak (200).
    a = np.uint8([[0, 20, 200, 100, 110, 110, 100, 0]])
    out, r = measure(a, height=40)
    np.testing.assert_array_equal(out, [[0, 0, 40, 0, 10, 10, 0, 0]])
    assert r["full_height_pixels"] == 1 and r["nonzero_pixels"] == 3
    dark, _ = measure(255 - a, mode="暗谷 H-basin", height=40)
    np.testing.assert_array_equal(out, dark)


def test_diagonal_propagation():
    a = np.zeros((4, 4), np.uint8)
    a[1, 1] = 200
    a[2, 2] = 100
    four, _ = measure(a, height=40, connect="4 邻域")
    eight, _ = measure(a, height=40, connect="8 邻域")
    assert four[2, 2] == 40 and eight[2, 2] == 0


@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (8, 1), (12, 15)])
@pytest.mark.parametrize("level", [0, 20, 173, 255])
@pytest.mark.parametrize("mode", ["亮峰 H-dome", "暗谷 H-basin"])
def test_tiny_and_flat(shape, level, mode):
    a = np.full(shape, level, np.uint8)
    out, r = measure(a, mode=mode)
    expected = min(64, 255 - level if mode == "暗谷 H-basin" else level)
    np.testing.assert_array_equal(out, np.full(shape, expected, np.uint8))
    assert r["converged"] and r["performed_iterations"] == 1


def test_partial_and_work_limit():
    a = np.zeros((1000, 1000), np.uint8)
    a[50, 25:950] = 100
    a[50, 25] = 200
    partial, r = measure(a, height=40, limit=1)
    assert not r["converged"] and r["stop_reason"] == "iteration_limit"
    assert r["performed_iterations"] == r["effective_limit"] == 1
    bounded, q = measure(a, height=40, limit=512)
    assert not q["converged"] and q["stop_reason"] == "work_limit"
    assert q["performed_iterations"] == 100
    assert np.all(partial >= bounded) and np.any(partial > bounded)
    crop = a[45:55, 20:125]
    full, s = measure(crop, height=40)
    assert s["converged"] and np.all(bounded[45:55, 20:125] == full)


def test_invalid_and_caps():
    with pytest.raises(ValueError, match="100 万"):
        measure(np.broadcast_to(np.uint8(0), (1001, 1000)))
    for p in [dict(height=0), dict(height=256), dict(limit=0), dict(connect="6")]:
        with pytest.raises(ValueError):
            measure(np.zeros((5, 5), np.uint8), **p)
