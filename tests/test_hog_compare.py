import cv2
import numpy as np
import pytest

from engine import run


def compare(a, b, cell=8, bins=9):
    report = {}
    out = run(a, "hog_compare", {"cell": cell, "bins": bins}, b, report=report)
    return out, report


@pytest.mark.parametrize("cell", [8, 16, 24, 32])
@pytest.mark.parametrize("bins", [4, 9, 12])
def test_matches_native_for_all_cells_and_representative_bins(cell, bins):
    rng = np.random.default_rng(19)
    a = rng.integers(0, 256, (71, 101, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (71, 101), dtype=np.uint8)
    out, r = compare(a, b, cell, bins)
    w, h = 101 // cell * cell, 71 // cell * cell
    src = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)[:h, :w].copy()
    ref = b[:h, :w].copy()
    native = cv2.HOGDescriptor(
        _winSize=(w, h),
        _blockSize=(2 * cell, 2 * cell),
        _blockStride=(cell, cell),
        _cellSize=(cell, cell),
        _nbins=bins,
        _gammaCorrection=False,
        _signedGradient=False,
    )
    u = native.compute(src).ravel().astype(float)
    v = native.compute(ref).ravel().astype(float)
    assert r["input_wh"] == [101, 71]
    assert r["used_wh"] == [w, h]
    assert r["discarded_right_bottom"] == [101 - w, 71 - h]
    assert r["descriptor_length"] == native.getDescriptorSize() == len(u)
    assert r["source_norm"] == pytest.approx(np.linalg.norm(u))
    assert r["reference_norm"] == pytest.approx(np.linalg.norm(v))
    assert r["cosine_similarity"] == pytest.approx(
        np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    )
    assert r["l2_distance"] == pytest.approx(np.linalg.norm(u - v))
    np.testing.assert_array_equal(out, cv2.absdiff(src, ref))


def test_same_offset_different_orientation_and_ignored_edges():
    y, x = np.mgrid[:35, :63]
    a, b = np.uint8(x * 2), np.uint8(y * 2)
    same, report = compare(a, a)
    assert report["cosine_similarity"] == pytest.approx(1)
    assert report["l2_distance"] == 0 and not same.any()
    diff, r = compare(a, b)
    assert r["cosine_similarity"] < 0.01 and r["l2_distance"] > 0 and diff.any()
    changed, r = compare(a, a + 32)
    assert r["cosine_similarity"] == pytest.approx(1)
    assert r["l2_distance"] == 0 and np.all(changed == 32)
    ref = a.copy()
    ref[32:, :] = 255
    ref[:, 56:] = 255
    diff, r = compare(a, ref)
    assert not diff.any() and r["l2_distance"] == 0
    assert r["used_wh"] == [56, 32]


def test_flat_null_cosine_and_validation():
    a = np.full((32, 32), 45, np.uint8)
    b = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
    out, report = compare(a, a + 10)
    assert np.all(out == 10) and report["l2_distance"] == 0
    assert report["source_norm"] == report["reference_norm"] == 0
    assert report["cosine_similarity"] is None
    for x, y in ((a, b), (b, a)):
        _, r = compare(x, y)
        assert r["cosine_similarity"] is None
        assert r["l2_distance"] == pytest.approx(
            max(r["source_norm"], r["reference_norm"])
        )
    with pytest.raises(ValueError, match="参考图"):
        compare(a, None)
    with pytest.raises(ValueError, match="尺寸不同"):
        compare(a, b[:-1])
    with pytest.raises(ValueError, match="两个完整"):
        compare(a, a, cell=32)
    a = np.zeros((1000, 1000), np.uint8)
    with pytest.raises(ValueError, match="50 万"):
        compare(a, a, cell=8, bins=12)
    a = np.zeros((1001, 1000), np.uint8)
    with pytest.raises(ValueError, match="100 万"):
        compare(a, a)
