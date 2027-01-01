import json

import cv2
import numpy as np
import pytest

from engine import run
from sample import reconstruction_chart


def measure(a, **updates):
    report = {}
    out = run(
        a,
        "morph_reconstruct",
        dict(mode="开重建", k=3, connect="8 邻域", limit=256) | updates,
        report=report,
    )
    assert out.dtype == np.uint8 and out.shape == a.shape[:2]
    json.dumps(report, allow_nan=False)
    return out, report


@pytest.mark.parametrize("mode", ["开重建", "闭重建"])
@pytest.mark.parametrize("connect", ["4 邻域", "8 邻域"])
@pytest.mark.parametrize("color", [False, True])
def test_independent_geodesic_reference(mode, connect, color):
    a = np.uint8(
        [
            [20, 40, 70, 10],
            [90, 80, 80, 60],
            [0, 140, 220, 60],
            [50, 50, 100, 80],
            [120, 90, 30, 50],
        ]
    )
    if color:
        a = np.stack((a, a // 2, 255 - a), axis=-1)
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    else:
        g = a
    mask = 255 - g if mode == "闭重建" else g
    padded = np.pad(mask, 1, mode="edge")
    marker = np.array(
        [
            [padded[y : y + 3, x : x + 3].min() for x in range(g.shape[1])]
            for y in range(g.shape[0])
        ],
        np.uint8,
    )
    offsets = [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)]
    if connect == "8 邻域":
        offsets.extend([(1, 1), (1, -1), (-1, 1), (-1, -1)])
    for i in range(256):
        p = np.pad(marker, 1, mode="edge")
        updated = np.array(
            [
                [
                    min(
                        mask[y, x], max(p[y + 1 + dy, x + 1 + dx] for dy, dx in offsets)
                    )
                    for x in range(g.shape[1])
                ]
                for y in range(g.shape[0])
            ],
            np.uint8,
        )
        if np.array_equal(updated, marker):
            break
        marker = updated
    actual, r = measure(a, mode=mode, connect=connect)
    expected = 255 - updated if mode == "闭重建" else updated
    np.testing.assert_array_equal(actual, expected)
    assert (
        r["converged"]
        and r["performed_iterations"] == i + 1
        and r["last_changed_pixels"] == 0
    )
    assert r["changed_pixels"] == np.count_nonzero(expected != g)


def test_spur_preserved_and_isolated_dot_removed():
    a = reconstruction_chart()
    opened, r = measure(a, k=9)
    ordinary = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    assert r["converged"]
    assert opened[65, 180] == 220 and ordinary[65, 180] == 105
    assert opened[65, 245] == 105
    closed, _ = measure(a, k=9, mode="闭重建")
    assert closed[183, 180] == 25 and closed[183, 245] == 105
    opposite, _ = measure(255 - a, k=9)
    np.testing.assert_array_equal(closed, 255 - opposite)


def test_diagonal_connectivity():
    a = np.zeros((16, 16), np.uint8)
    a[2:7, 2:7] = 220
    a[7, 7] = 220
    a[12, 12] = 220
    four, _ = measure(a, connect="4 邻域")
    eight, _ = measure(a, connect="8 邻域")
    assert four[7, 7] == 0 and eight[7, 7] == 220
    assert four[12, 12] == eight[12, 12] == 0


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (12, 14)])
@pytest.mark.parametrize("mode", ["开重建", "闭重建"])
def test_constant_and_tiny(shape, mode):
    a = np.full(shape, 173, np.uint8)
    out, r = measure(a, k=31, mode=mode)
    np.testing.assert_array_equal(out, a)
    assert r["converged"] and r["performed_iterations"] == 1
    assert r["changed_pixels"] == 0


def test_iteration_and_work_limit():
    a = reconstruction_chart()
    partial, r = measure(a, k=9, limit=1)
    full, q = measure(a, k=9, limit=256)
    assert not r["converged"] and r["stop_reason"] == "iteration_limit"
    assert (
        r["performed_iterations"] == r["effective_limit"] == 1
        and r["last_changed_pixels"] > 0
    )
    assert np.all(partial <= full) and q["converged"] and np.any(partial < full)
    a = np.zeros((1000, 1000), np.uint8)
    a[20:60, 20:60] = 255
    a[40, 60:940] = 255
    out, r = measure(a, limit=512)
    assert not r["converged"] and r["stop_reason"] == "work_limit"
    assert r["performed_iterations"] == r["effective_limit"] == 100
    assert r["last_changed_pixels"] > 0 and out[40, 900] == 0


def test_invalid_and_caps():
    with pytest.raises(ValueError, match="100 万"):
        measure(np.broadcast_to(np.uint8(0), (1001, 1000)))
    for p in [dict(limit=0), dict(limit=513), dict(k=4)]:
        with pytest.raises(ValueError):
            measure(np.zeros((5, 5), np.uint8), **p)
