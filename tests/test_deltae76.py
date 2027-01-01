"""CIE76 numerical checks independent of OpenCV's Lab lookup tables."""

import numpy as np
import pytest

from engine import run


def compare(a, ref, display_max=50, threshold=10):
    report = {}
    out = run(
        a,
        "deltae76",
        dict(display_max=display_max, threshold=threshold),
        ref,
        report=report,
    )
    return out, report


def srgb_to_lab(rgb):
    s = np.asarray(rgb, dtype=float) / 255
    linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = linear @ matrix.T / [0.95047, 1, 1.08883]
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    x, y, z = f.T
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


def test_primary_patch_distances_in_true_lab_not_uint8_codes():
    colors = np.uint8(
        [[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]]
    )
    a, b = (
        colors[None, :, ::-1].copy(),
        np.roll(colors, -1, axis=0)[None, :, ::-1].copy(),
    )
    distances = np.linalg.norm(
        srgb_to_lab(colors) - srgb_to_lab(np.roll(colors, -1, axis=0)), axis=-1
    )
    image, r = compare(a, b, display_max=200, threshold=110)
    assert list(image.shape) == [1, 5] and image.dtype == np.uint8
    np.testing.assert_allclose(
        image[0], np.rint(np.clip(distances * 255 / 200, 0, 255)), atol=1
    )
    for key, truth in zip(
        ["mean_delta_e", "median_delta_e", "p95_delta_e", "max_delta_e"],
        [
            distances.mean(),
            np.median(distances),
            np.percentile(distances, 95),
            distances.max(),
        ],
    ):
        assert r[key] == pytest.approx(truth, abs=0.18)
    assert r["above_count"] == np.count_nonzero(distances > 110)
    assert r["above_fraction"] == r["above_count"] / 5
    assert r["pixels"] == 5


def test_display_and_threshold_independent_mixed_gray_exact_p95():
    a = np.zeros((2, 5), np.uint8)
    b = np.zeros((2, 5, 3), np.uint8)
    b[1, 4] = 255
    full, r = compare(a, b, display_max=100, threshold=0)
    half, r2 = compare(a, b, display_max=200, threshold=100)
    assert full[1, 4] == 255 and half[1, 4] == 128
    assert np.count_nonzero(full) == 1
    for key, val in [
        ("mean_delta_e", 10),
        ("p95_delta_e", 55),
        ("median_delta_e", 0),
        ("max_delta_e", 100),
    ]:
        assert r[key] == pytest.approx(val, abs=1e-4)
        assert r2[key] == r[key]
    assert r["above_count"] == 1 and r2["above_count"] == 0
    assert r["above_fraction"] == 0.1


def test_equivalent_gray_channels_and_strips():
    a = np.random.default_rng(77).integers(256, size=(311, 433), dtype=np.uint8)
    b = np.repeat(a[:, :, None], 3, axis=2)
    out, r = compare(a, b, threshold=0)
    assert not out.any() and r["max_delta_e"] == r["above_count"] == 0
    assert r["pixels"] == a.size


@pytest.mark.parametrize(
    "ref,msg", [(None, "参考图"), (np.zeros((3, 2), np.uint8), "尺寸不同")]
)
def test_reject_missing_or_unaligned_size(ref, msg):
    with pytest.raises(ValueError, match=msg):
        compare(np.zeros((2, 3), np.uint8), ref)
