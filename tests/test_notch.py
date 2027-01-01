"""Numerical truth from independent harmonic projection and numpy FFT oracles."""

import cv2
import numpy as np
import pytest

from engine import run


def process(a, kx, ky, radius=0, strength=100):
    d = {}
    out = run(
        a,
        "notch_reject",
        dict(kx=kx, ky=ky, radius=radius, strength=strength),
        report=d,
    )
    return out, d


@pytest.mark.parametrize("shape,ky", [((63, 81), -5), ((64, 80), 5), ((65, 80), 0)])
def test_removes_only_selected_harmonic(shape, ky):
    y, x = np.indices(shape)
    phase = 2 * np.pi * (9 * x / shape[1] + ky * y / shape[0])
    clean = 126 + 14 * np.cos(2 * np.pi * x / shape[1])
    src = np.rint(clean + 45 * np.sin(phase)).astype(np.uint8)
    original = src.copy()
    out, d = process(src, 9, ky)
    tone = lambda a: abs(np.mean(a * np.exp(-1j * phase))) ** 2  # noqa: E731
    assert tone(out) < 0.0001 * tone(src)
    assert np.max(np.abs(out - clean)) < 1.1
    assert np.array_equal(src, original) and not np.shares_memory(out, src)
    assert abs(np.mean(out) - np.mean(src)) < 0.1
    assert d["center_bins"] == [9, ky] and d["selected_bins"] == 2


def test_nyquist_and_wrap_match_independent_periodic_mask():
    h, w = 16, 20
    a = np.random.default_rng(22).integers(70, 180, (h, w), dtype=np.uint8)
    y, x = np.indices((h, w))
    for kx, ky, r in ((10, 8, 0), (10, -7, 3), (1, 0, 3), (1, -1, 24)):
        out, d = process(a, kx, ky, r, strength=50)
        mask = np.zeros_like(a, dtype=bool)
        for sign in (-1, 1):
            dx = abs(x - (sign * kx % w))
            dy = abs(y - (sign * ky % h))
            mask |= np.minimum(dx, w - dx) ** 2 + np.minimum(dy, h - dy) ** 2 <= r * r
        mask[0, 0] = False
        assert d["selected_bins"] == np.count_nonzero(mask)
        expected = np.fft.ifft2(np.fft.fft2(a) * (1 - 0.5 * mask)).real
        assert np.max(np.abs(out - expected)) <= 0.501


def test_nyquist_single_bin_half_strength():
    a = np.tile(np.uint8([160, 80]), (7, 8))
    out, d = process(a, 2048, 0, strength=50)
    assert d["center_bins"] == [8, 0] and d["selected_bins"] == 1
    assert np.array_equal(out, np.tile(np.uint8([140, 100]), (7, 8)))


def test_zero_strength_dc_constant_and_tiny_grid():
    rng = np.random.default_rng(151)
    color = rng.integers(0, 256, (17, 13, 3), dtype=np.uint8)
    for kx, ky, strength in [(3, 6, 0), (0, 0, 100)]:
        out, d = process(color, kx, ky, radius=3, strength=strength)
        assert np.array_equal(out, cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
        if (kx, ky) == (0, 0):
            assert d["selected_bins"] == 0
    for shape in [(1, 1), (1, 9), (13, 1), (32, 48)]:
        flat = np.full(shape, 203, np.uint8)
        assert np.array_equal(process(flat, 12, -6, radius=24)[0], flat)


def test_size_bound():
    with pytest.raises(ValueError, match="1,048,576"):
        process(np.zeros((1024, 1025), np.uint8), 3, 2)
