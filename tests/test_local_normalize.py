import json

import cv2
import numpy as np
import pytest

from engine import run


def measure(a, **updates):
    report = {}
    out = run(
        a, "local_normalize", dict(k=3, sigma_floor=5, gain=32) | updates, report=report
    )
    assert out.dtype == np.uint8 and out.shape == a.shape[:2]
    json.dumps(report, allow_nan=False)
    return out, report


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("k", [3, 5])
def test_hand_computable_reflected_neighbors(color, k):
    a = np.uint8([[20, 40, 70], [90, 10, 80], [0, 140, 220], [50, 50, 100]])
    if color:
        a = np.stack((a, 255 - a, a // 2), axis=-1)
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    else:
        g = a
    sigma, mapped = np.empty(g.shape), np.empty(g.shape)
    p = k // 2
    padded = np.pad(g.astype(np.float64), p, mode="reflect")
    for y, x in np.ndindex(g.shape):
        window = padded[y : y + k, x : x + k]
        m = window.mean()
        sigma[y, x] = window.std()
        mapped[y, x] = 128 + 120 * (g[y, x] - m) / max(sigma[y, x], 30)
    expected = np.uint8(np.rint(np.clip(mapped, 0, 255)))
    actual, r = measure(a, k=k, gain=120, sigma_floor=30)
    np.testing.assert_array_equal(actual, expected)
    assert r["sigma_min"] == pytest.approx(sigma.min(), abs=1e-8)
    assert r["sigma_max"] == pytest.approx(sigma.max(), abs=1e-8)
    assert r["floored_pixels"] == np.count_nonzero(sigma < 30)
    assert r["clipped_pixels"] == np.count_nonzero((mapped < 0) | (mapped > 255))
    assert r["floored_fraction"] == pytest.approx(r["floored_pixels"] / g.size)
    assert r["clipped_fraction"] == pytest.approx(r["clipped_pixels"] / g.size)


@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (8, 1), (12, 14)])
@pytest.mark.parametrize("value", [0, 255])
def test_constant_tiny_and_large_window(shape, value):
    a = np.full(shape, value, np.uint8)
    out, r = measure(a, k=101, gain=128, sigma_floor=1)
    np.testing.assert_array_equal(out, np.full(shape, 128, np.uint8))
    assert r["sigma_min"] == r["sigma_max"] == 0
    assert r["floored_fraction"] == 1 and r["clipped_pixels"] == 0


def test_gain_floor_and_affine_brightness():
    a = np.uint8([[20, 35, 45], [55, 26, 64], [40, 70, 83], [90, 30, 66]])
    ref, r = measure(a, sigma_floor=1)
    bright, other = measure(np.uint8(2 * a + 20), sigma_floor=1)
    np.testing.assert_array_equal(bright, ref)
    assert other["sigma_max"] == pytest.approx(2 * r["sigma_max"])
    _, floored = measure(a, sigma_floor=64)
    assert floored["floored_fraction"] == 1
    high, r = measure(a, sigma_floor=1, gain=128)
    assert r["clipped_pixels"] > 0 and (high == 0).any() and (high == 255).any()


def test_invalid_and_limits():
    with pytest.raises(ValueError, match="150 万"):
        measure(np.broadcast_to(np.uint8(0), (1501, 1000)))
    for edits in [dict(k=4), dict(sigma_floor=0), dict(gain=129)]:
        with pytest.raises(ValueError):
            measure(np.zeros((5, 5), np.uint8), **edits)
