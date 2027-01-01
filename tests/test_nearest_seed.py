import json

import cv2
import numpy as np
import pytest

from engine import run


def measure(a, ref, **updates):
    r = {}
    out = run(
        a,
        "nearest_seed",
        dict(ref_level=127, ref_side="亮前景") | updates,
        ref,
        report=r,
    )
    assert out.shape == a.shape and out.dtype == a.dtype
    json.dumps(r, allow_nan=False)
    return out, r


def test_separated_seed_pixels_not_connected_component():
    a = np.uint8([[10, 50, 100, 20, 30, 200, 70, 80]])
    ref = np.uint8([[0, 255, 255, 0, 0, 255, 0, 0]])
    out, r = measure(a, ref)
    # Adjacent seeds retain different source values; nearest CCOMP alone
    # cannot distinguish each of these known pixels as a separate source.
    np.testing.assert_array_equal(out, [[50, 50, 100, 100, 200, 200, 200, 200]])
    assert r["known_pixels"] == 3 and r["propagated_pixels"] == 5
    assert r["changed_pixels"] == 5 and r["known_fraction"] == 3 / 8
    assert r["max_approx_distance_px"] == pytest.approx(2)
    assert r["mean_propagated_approx_distance_px"] == pytest.approx(6 / 5)


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("dark", [False, True])
def test_native_labels_and_source_colors(color, dark):
    rng = np.random.default_rng(15)
    a = rng.integers(0, 256, (13, 17, 3) if color else (13, 17), dtype=np.uint8)
    # Non-contiguous source view tests row stride and absence of modification.
    a = a[:, ::-1]
    original = a.copy()
    ref = rng.integers(0, 256, (13, 17, 3), dtype=np.uint8)[:, ::-1]
    reference_original = ref.copy()
    g = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    seeds = g <= 127 if dark else g > 127
    out, r = measure(a, ref, ref_side="暗前景" if dark else "亮前景")
    d, labels = cv2.distanceTransformWithLabels(
        np.uint8(~seeds), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    expected = np.empty_like(a)
    lookup = {
        int(label): value for label, value in zip(labels[seeds], a[seeds], strict=True)
    }
    for y, x in np.ndindex(seeds.shape):
        expected[y, x] = lookup[int(labels[y, x])]
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(out[seeds], a[seeds])
    np.testing.assert_array_equal(a, original)
    np.testing.assert_array_equal(ref, reference_original)
    assert r["known_pixels"] == seeds.sum()
    assert r["max_approx_distance_px"] == pytest.approx(d.max())
    assert r["mean_propagated_approx_distance_px"] == pytest.approx(d[~seeds].mean())


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (8, 1), (10, 12, 3)])
def test_all_known_identity_and_empty(shape):
    a = np.random.default_rng(3).integers(0, 256, shape, dtype=np.uint8)
    mask = np.full(a.shape[:2], 127, np.uint8)
    out, r = measure(a, mask, ref_side="暗前景")
    np.testing.assert_array_equal(out, a)
    assert (
        r["known_fraction"] == 1 and r["propagated_pixels"] == r["changed_pixels"] == 0
    )
    assert r["mean_propagated_approx_distance_px"] == r["max_approx_distance_px"] == 0
    with pytest.raises(ValueError, match="没有已知种子"):
        measure(a, mask)


def test_one_seed_corner_and_tie():
    a = np.uint8([[20, 40, 60], [80, 100, 120], [140, 160, 180]])
    ref = np.zeros(a.shape, np.uint8)
    ref[0, 0] = 255
    out, r = measure(a, ref)
    np.testing.assert_array_equal(out, np.full_like(a, 20))
    assert r["max_approx_distance_px"] == pytest.approx(2.8, abs=0.01)
    ref[0, 2] = 255
    out, r = measure(a, ref)
    assert np.all(np.isin(out, [20, 60]))
    assert out[0, 0] == 20 and out[0, 2] == 60
    assert out[0, 1] in (20, 60)


def test_invalid_reference_limits_and_invalid_labels(monkeypatch):
    a = np.zeros((5, 5), np.uint8)
    with pytest.raises(ValueError, match="参考"):
        measure(a, None)
    with pytest.raises(ValueError, match="尺寸"):
        measure(a, np.zeros((4, 5), np.uint8))
    big = np.broadcast_to(np.uint8(0), (1001, 1000))
    with pytest.raises(ValueError, match="100 万"):
        measure(big, big)
    ref = np.zeros_like(a)
    ref[0, 0] = ref[0, 1] = 255
    monkeypatch.setattr(
        cv2,
        "distanceTransformWithLabels",
        lambda *args, **kw: (
            np.ones_like(a, dtype=np.float32),
            np.ones_like(a, dtype=np.int32),
        ),
    )
    with pytest.raises(ValueError, match="标签"):
        measure(a, ref)
