import cv2
import numpy as np
import pytest

from engine import run
from lbp_compare_ops import uniform_lbp_lut


def compare(a, b, **params):
    r = {}
    out = run(
        a,
        "lbp_compare",
        {"radius": 1, "offset": 0, "coding": "原始 256 类", "grid": 1} | params,
        b,
        report=r,
    )
    return out, r


def reflect(i, n):
    if n == 1:
        return 0
    j = i % (2 * n - 2)
    return min(j, 2 * n - 2 - j)


def independent_codes(a, radius, offset):
    h, w = a.shape
    bits = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    out = np.zeros(a.shape, np.uint8)
    for y, x in np.ndindex(a.shape):
        for i, (dy, dx) in enumerate(bits):
            v = a[reflect(y + dy * radius, h), reflect(x + dx * radius, w)]
            if int(v) >= int(a[y, x]) + offset:
                out[y, x] |= 1 << i
    return out


def test_known_pattern_and_histogram_distances():
    a = np.uint8([[0, 255]])
    b = np.uint8([[0, 0]])
    codes = independent_codes(a, 1, 0)
    np.testing.assert_array_equal(codes, [[255, 34]])
    out, r = compare(a, b)
    np.testing.assert_array_equal(out, [[0, 255]])
    assert r["l1_distance"] == pytest.approx(1)
    assert r["chi_square_symmetric"] == pytest.approx(1 / 3)
    assert r["hellinger_distance"] == pytest.approx(np.sqrt(1 - np.sqrt(0.5)))
    assert r["histogram_intersection"] == pytest.approx(0.5)
    assert r["mismatch_pixels"] == 1 and r["mismatch_fraction"] == 0.5


def test_uniform_lut_all_codes_all_rotations():
    lut = uniform_lbp_lut()
    for code in range(256):
        seq = [(code >> bit) & 1 for bit in range(8)]
        changes = sum(seq[i] != seq[(i + 1) % 8] for i in range(8))
        expect = sum(seq) if changes <= 2 else 9
        assert lut[code] == expect
        for shift in range(8):
            r = ((code << shift) | (code >> (8 - shift))) & 255
            assert lut[code] == lut[r]


@pytest.mark.parametrize("coding", ["原始 256 类", "循环均匀 10 类"])
@pytest.mark.parametrize("grid", [1, 2, 3, 4])
def test_independent_oracle_odd_regions(coding, grid):
    rng = np.random.default_rng(61)
    a = rng.integers(0, 256, (7, 11, 3), np.uint8)
    b = rng.integers(0, 256, (7, 11), np.uint8)
    left = independent_codes(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), 3, -11)
    right = independent_codes(b, 3, -11)
    bins = 256
    if coding == "循环均匀 10 类":
        left, right = uniform_lbp_lut()[left], uniform_lbp_lut()[right]
        bins = 10

    def desc(im):
        rows = []
        # Use exact floor boundaries, including every pixel.
        for y, x in np.ndindex(grid, grid):
            patch = im[
                y * 7 // grid : (y + 1) * 7 // grid,
                x * 11 // grid : (x + 1) * 11 // grid,
            ]
            rows.append(
                np.bincount(patch.ravel(), minlength=bins) / patch.size / grid**2
            )
        return np.concatenate(rows)

    p, q = desc(left), desc(right)
    out, r = compare(a, b, radius=3, offset=-11, coding=coding, grid=grid)
    np.testing.assert_array_equal(out, np.uint8(left != right) * 255)
    assert r["descriptor_length"] == grid**2 * bins
    assert r["source_frequency_sum"] == pytest.approx(1)
    assert r["reference_frequency_sum"] == pytest.approx(1)
    assert r["l1_distance"] == pytest.approx(np.abs(p - q).sum())
    valid = p + q > 0
    assert r["chi_square_symmetric"] == pytest.approx(
        np.sum((p[valid] - q[valid]) ** 2 / (p[valid] + q[valid])) / 2
    )
    assert r["hellinger_distance"] == pytest.approx(
        np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2) / 2)
    )
    assert r["histogram_intersection"] == pytest.approx(np.minimum(p, q).sum())


def test_global_vs_grid_and_monotonic_offset():
    a = np.zeros((32, 32), np.uint8)
    a[:, 16:] = (np.indices((32, 16)).sum(axis=0) % 2) * 180
    b = a[:, ::-1].copy()
    out, glob = compare(a, b, coding="循环均匀 10 类")
    assert out.any() and glob["l1_distance"] == 0
    _, spatial = compare(a, b, coding="循环均匀 10 类", grid=2)
    assert spatial["l1_distance"] > 0
    for code in ["原始 256 类", "循环均匀 10 类"]:
        out, r = compare(a, a + 40, coding=code, grid=3)
        assert not out.any() and r["l1_distance"] == r["hellinger_distance"] == 0
        assert r["histogram_intersection"] == pytest.approx(1)


@pytest.mark.parametrize("shape", [(1, 1), (1, 3), (3, 1), (11, 13)])
def test_constant_tiny_and_offset(shape):
    a, b = np.full(shape, 30, np.uint8), np.full(shape, 80, np.uint8)
    for offset in [-50, 0, 50]:
        out, r = compare(a, b, radius=10, offset=offset)
        assert not out.any() and r["chi_square_symmetric"] == 0
        assert r["histogram_intersection"] == pytest.approx(1)
    with pytest.raises(ValueError, match="参考图"):
        compare(a, None)
    with pytest.raises(ValueError, match="尺寸不同"):
        compare(a, b.repeat(2, axis=0))


def test_cap_and_invalid_grid():
    with pytest.raises(ValueError, match="区域数超过"):
        compare(np.zeros((2, 5), np.uint8), np.zeros((2, 5), np.uint8), grid=3)
    a = np.zeros((1001, 1000), np.uint8)
    with pytest.raises(ValueError, match="100 万"):
        compare(a, a)
