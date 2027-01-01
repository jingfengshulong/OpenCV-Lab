"""SSIM numerical oracles independent of the implementation's GaussianBlur."""

import cv2
import numpy as np
import pytest

from engine import run
from operators import OPS


def compare(a, b, **kw):
    p = {spec["key"]: spec["default"] for spec in OPS["ssim_map"]["params"]}
    report = {}
    out = run(a, "ssim_map", {**p, **kw}, b, report=report)
    return out, report


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (12, 1), (79, 63), (519, 257)])
def test_exact_identity(shape):
    a = np.random.default_rng(13).integers(256, size=shape, dtype=np.uint8)
    out, report = compare(a, a)
    assert np.all(out == 255) and report["mean_ssim"] == pytest.approx(1, abs=1e-12)
    assert report["pixels"] == a.size and report["data_range"] == 255


@pytest.mark.parametrize("x,y", [(0, 255), (4, 60), (127, 255), (0, 0)])
def test_constant_luminance_closed_form(x, y):
    a, b = (np.full((3, 2), n, np.uint8) for n in (x, y))
    expected = (2 * x * y + 2.55**2) / (x * x + y * y + 2.55**2)
    out, report = compare(a, b, window=21)
    assert report["mean_ssim"] == pytest.approx(expected, abs=1e-12)
    assert np.all(out == np.rint((expected + 1) * 127.5))


def test_negative_structure_and_luminance_only():
    a = ((np.indices((48, 48)).sum(0) % 2) * 255).astype(np.uint8)
    out, report = compare(a, 255 - a)
    assert out.max() < 3 and report["mean_ssim"] < -0.99
    color = np.uint8([[[255, 0, 0], [0, 0, 255]]])
    assert np.all(compare(color, np.uint8([[29, 76]]))[0] == 255)


def test_reflected_population_windows_against_numpy_across_strip_seam():
    rng = np.random.default_rng(34)
    x = rng.integers(256, size=(520, 256), dtype=np.uint8)
    y = x.copy()
    y[195:370] = cv2.GaussianBlur(y, (7, 7), 1.1)[195:370]
    k, sigma = 5, 0.9
    ij = np.arange(-(k // 2), k // 2 + 1)
    weights = np.exp(-(ij[:, None] ** 2 + ij[None, :] ** 2) / (2 * sigma**2))
    weights /= weights.sum()

    def windows(a):
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(a.astype(float), k // 2, mode="reflect"), (k, k)
        )

    X, Y = windows(x), windows(y)

    def avg(a):
        return np.einsum("ijkl,kl->ij", a, weights)

    mx, my = avg(X), avg(Y)
    X, Y = X - mx[:, :, None, None], Y - my[:, :, None, None]
    expected = (2 * mx * my + 2.55**2) / (mx**2 + my**2 + 2.55**2)
    expected *= (2 * avg(X * Y) + 7.65**2) / (avg(X * X) + avg(Y * Y) + 7.65**2)
    out, r = compare(x, y, window=k, sigma=sigma)
    assert r["mean_ssim"] == pytest.approx(expected.mean(), abs=1e-12)
    assert np.array_equal(out, np.rint(127.5 * (1 + expected)).astype(np.uint8))
    assert np.all(out[:190] == 255) and out[200:360].mean() < 225


def test_ref_and_grid_validation():
    a = np.zeros((7, 12), np.uint8)
    for b, msg in [(None, "参考图"), (a.T, "尺寸不同")]:
        with pytest.raises(ValueError, match=msg):
            compare(a, b)
    for params in [dict(window=6), dict(sigma=float("nan")), dict(sigma=0)]:
        with pytest.raises(ValueError):
            compare(a, a, **params)
