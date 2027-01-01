import json

import cv2
import numpy as np
import pytest

from engine import run


def measure(a, **params):
    r = {}
    out = run(a, "detail_enhance", dict(sigma=10, range_sigma=0.15) | params, report=r)
    assert out.shape == (*a.shape[:2], 3) and out.dtype == np.uint8
    json.dumps(r, allow_nan=False)
    return out, r


def fixture(shape=(37, 61)):
    y, x = np.indices(shape)
    # Colored halves, repetitive faint texture, smooth brightness and high-contrast edge.
    base = np.where(x < shape[1] // 2, 70, 145).astype(np.uint8)
    texture = ((x + y) % 3) * 5
    return np.uint8(np.stack((base + texture, base + y % 20, base + 30), axis=-1))


@pytest.mark.parametrize("shape", [(3, 3), (3, 17), (17, 3), (37, 61)])
@pytest.mark.parametrize("sigma,range_sigma", [(1, 0.05), (10, 0.15), (160, 1)])
@pytest.mark.parametrize("color", [False, True])
def test_native_reference_and_reports(shape, sigma, range_sigma, color):
    a = fixture(shape)
    if not color:
        a = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    snapshot = a.copy()
    src = a if color else np.repeat(a[:, :, None], 3, axis=2)
    expected = cv2.detailEnhance(src, sigma_s=sigma, sigma_r=range_sigma)
    actual, r = measure(a, sigma=sigma, range_sigma=range_sigma)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(a, snapshot)
    delta = np.abs(actual.astype(np.int16) - src.astype(np.int16))
    assert r["input_wh"] == [shape[1], shape[0]]
    assert r["input_channels"] == (3 if color else 1) and r["output_channels"] == 3
    assert r["changed_pixels"] == np.count_nonzero(np.max(delta, axis=2))
    assert r["mean_abs_channel_delta"] == delta.mean()
    assert r["max_abs_channel_delta"] == delta.max()
    assert r["gray_std_before"] == cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).std()
    assert r["gray_std_after"] == cv2.cvtColor(expected, cv2.COLOR_BGR2GRAY).std()


@pytest.mark.parametrize("shape", [(9, 11), (9, 11, 3)])
@pytest.mark.parametrize("value", [0, 100, 255])
def test_flat(shape, value):
    a = np.full(shape, value, dtype=np.uint8)
    actual, r = measure(a)
    # Some uint8/Lab conversions can shift a middle gray by a level.
    src = a if a.ndim == 3 else np.repeat(a[:, :, None], 3, axis=2)
    np.testing.assert_array_equal(
        actual, cv2.detailEnhance(src, sigma_s=10, sigma_r=0.15)
    )
    assert r["gray_std_before"] == r["gray_std_after"] == 0


def test_parameters_control_actual_output():
    a = fixture()
    near, _ = measure(a, sigma=1, range_sigma=0.05)
    far, _ = measure(a, sigma=160, range_sigma=1)
    assert not np.array_equal(near, far)


@pytest.mark.parametrize("shape", [(1, 3), (8, 2), (1001, 1000)])
def test_bounds(shape):
    with pytest.raises(ValueError, match="细节增强短边至少"):
        measure(np.broadcast_to(np.uint8(0), shape))


@pytest.mark.parametrize(
    "p", [{"sigma": 0}, {"sigma": 161}, {"range_sigma": 0}, {"range_sigma": 1.1}]
)
def test_parameter_bounds(p):
    with pytest.raises(ValueError):
        measure(fixture(), **p)
