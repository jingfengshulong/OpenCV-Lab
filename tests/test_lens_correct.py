import json

import cv2
import numpy as np
import pytest

from engine import run
from sample import lens_grid, lens_grid_clean


def measure(a, **updates):
    r = {}
    p = dict(focal=0.8, k1=-0.2, k2=0.05, p1=0.01, p2=-0.01, edge="填黑") | updates
    out = run(a, "lens_correct", p, report=r)
    json.dumps(r, allow_nan=False)
    assert out.shape == a.shape and out.dtype == a.dtype
    return out, r


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (13, 1), (9, 17), (12, 16, 3)])
def test_zero_exact_identity(shape):
    a = np.random.default_rng(5).integers(0, 256, shape, dtype=np.uint8)
    for edge in ("填黑", "复制"):
        out, r = measure(a, k1=0, k2=0, p1=0, p2=0, edge=edge)
        np.testing.assert_array_equal(out, a)
        assert r["sample_centers_inside"] == shape[0] * shape[1]
        assert r["sample_center_fraction"] == 1
        assert r["distortion_k1_k2_p1_p2_k3"] == [0] * 5
        assert r["camera_matrix"][0][2] == (shape[1] - 1) / 2
        assert r["camera_matrix"][1][2] == (shape[0] - 1) / 2


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("edge", ["填黑", "复制"])
def test_matches_native_reference(color, edge):
    a = np.random.default_rng(9).integers(
        0, 256, (51, 73, 3) if color else (51, 73), dtype=np.uint8
    )
    out, r = measure(a, focal=0.75, k1=0.3, k2=0.15, p1=-0.02, p2=0.015, edge=edge)
    k = np.array([[54.75, 0, 36], [0, 54.75, 25], [0, 0, 1]], np.float64)
    d = np.array([0.3, 0.15, -0.02, 0.015, 0])
    np.testing.assert_allclose(r["camera_matrix"], k)
    np.testing.assert_allclose(r["distortion_k1_k2_p1_p2_k3"], d)
    mx, my = cv2.initUndistortRectifyMap(k, d, None, k, (73, 51), cv2.CV_32FC1)
    ref = cv2.remap(
        a,
        mx,
        my,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT if edge == "填黑" else cv2.BORDER_REPLICATE,
    )
    np.testing.assert_array_equal(out, ref)
    count = np.count_nonzero((0 <= mx) & (mx <= 72) & (0 <= my) & (my <= 50))
    assert r["sample_centers_inside"] == count
    assert r["sample_center_fraction"] == pytest.approx(count / (73 * 51))
    assert 0 < count < 73 * 51


def test_grid_default_corrects_known_synthetic_model():
    clean = lens_grid_clean()
    distorted = lens_grid()
    corrected, _ = measure(distorted)

    def mae(a):
        return np.mean(
            np.abs(a[50:-50, 50:-50].astype(np.float64) - clean[50:-50, 50:-50])
        )

    assert mae(corrected) < mae(distorted) * 0.4


def test_tangential_only_is_not_radial_symmetry():
    a = np.tile(np.arange(100, dtype=np.uint8), (80, 1))
    out, r = measure(a, k1=0, k2=0, p1=0.02, p2=0, edge="复制")
    assert not np.array_equal(out, a)
    assert not np.array_equal(out[:40], np.flipud(out[40:]))
    assert r["distortion_k1_k2_p1_p2_k3"] == pytest.approx([0, 0, 0.02, 0, 0])


def test_caps_and_nonfinite_maps(monkeypatch):
    with pytest.raises(ValueError, match="150 万"):
        measure(np.broadcast_to(np.uint8(0), (1501, 1000)))
    with pytest.raises(ValueError):
        measure(np.zeros((10, 10), np.uint8), focal=0)
    with pytest.raises(ValueError):
        measure(np.zeros((10, 10), np.uint8), k1=float("nan"))
    monkeypatch.setattr(
        cv2,
        "initUndistortRectifyMap",
        lambda *args: (
            np.full((10, 10), np.nan, np.float32),
            np.zeros((10, 10), np.float32),
        ),
    )
    with pytest.raises(ValueError, match="非有限"):
        measure(np.zeros((10, 10), np.uint8))
