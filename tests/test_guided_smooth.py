"""Explicitly padded pixel windows are independent of the production box-filter path."""

import cv2
import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from engine import run, validate
from guided_ops import guided_smooth


def oracle(a, r, eps, border, raw=False):
    def avg(x):
        padded = np.pad(x, r, mode={"镜像": "reflect", "复制": "edge"}[border])
        return sliding_window_view(padded, (2 * r + 1, 2 * r + 1)).mean(axis=(-2, -1))

    mono = a.ndim == 2
    guide = (a if mono else cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)).astype(float) / 255
    u = avg(guide)
    variance = avg(guide**2) - u**2

    def fit(p):
        v = avg(p)
        k = (avg(guide * p) - u * v) / (variance + eps)
        return avg(k) * guide + avg(v - k * u)

    planes = a[..., None] if mono else a
    out = np.stack(
        [fit(p.astype(float) / 255) for p in np.moveaxis(planes, 2, 0)], axis=2
    )
    if raw:
        return out
    out = np.rint(255 * np.clip(out, 0, 1)).astype(np.uint8)
    return out[..., 0] if mono else out


@pytest.mark.parametrize("shape", [(203, 7, 3), (9, 10), (1, 1), (1, 4, 3)])
@pytest.mark.parametrize("border", ["镜像", "复制"])
@pytest.mark.parametrize("r,eps", [(0, 1), (2, 0.0001), (6, 0.1)])
def test_matches_direct_evaluation(shape, border, r, eps):
    a = np.random.default_rng(450).integers(0, 256, shape, np.uint8)
    before = a.copy()
    out, report = guided_smooth(a, r, eps, border)
    assert report["window"] == [2 * r + 1] * 2 and report["epsilon_normalized"] == eps
    np.testing.assert_array_equal(out, oracle(a, r, eps, border))
    np.testing.assert_array_equal(before, a)
    assert out.dtype == np.uint8 and not np.shares_memory(out, a)


def test_edge_regularizer_strength_and_isoluminant_boundary():
    a = np.full((3, 31), 24, np.uint8)
    a[:, 15:] = 224
    weak, _ = guided_smooth(a, 4, 0.0001, "镜像")
    strong, _ = guided_smooth(a, 4, 1, "镜像")
    assert weak[1, 15] - weak[1, 14] > 190 and strong[1, 15] - strong[1, 14] < 60
    bgr = np.empty((7, 31, 3), np.uint8)
    bgr[:] = [255, 0, 0]
    bgr[:, 15:] = [0, 0, 97]  # both produce gray 29
    assert np.ptp(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) == 0
    smooth, _ = guided_smooth(bgr, 4, 0.0001, "复制")
    assert 0 < smooth[3, 15, 0] < 255
    np.testing.assert_array_equal(smooth[0, 0], bgr[0, 0])
    constant = np.full_like(bgr, [0, 42, 255])
    np.testing.assert_array_equal(
        guided_smooth(constant, 32, 0.0001, "镜像")[0], constant
    )


@pytest.mark.parametrize(
    "params", [{"radius": 33}, {"epsilon": 0}, {"epsilon": 1.1}, {"border": "wrap"}]
)
def test_reject_invalid(params):
    with pytest.raises(ValueError):
        validate(
            "guided_smooth", {"radius": 2, "epsilon": 0.01, "border": "镜像", **params}
        )


def test_size_limit_precedes_allocation():
    a = np.broadcast_to(np.uint8(0), (2049, 2049))
    with pytest.raises(ValueError, match="像素"):
        run(a, "guided_smooth", {"radius": 1, "epsilon": 0.01, "border": "复制"})


def test_local_linear_prediction_saturates_instead_of_wrapping():
    a = np.random.default_rng(44).integers(0, 2, (13, 13, 3), np.uint8) * 255
    raw = oracle(a, 2, 0.0001, "镜像", raw=True)
    assert raw.min() < -0.1 and raw.max() > 1.1
    b, _ = guided_smooth(a, 2, 0.0001, "镜像")
    np.testing.assert_array_equal(
        b, np.clip(np.rint(raw * 255), 0, 255).astype(np.uint8)
    )
