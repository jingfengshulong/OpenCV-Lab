import cv2
import numpy as np
import pytest

from engine import run


def measure(a, **updates):
    report = {}
    image = run(a, "hog_cells", {"cell": 8, "bins": 9} | updates, report=report)
    assert image.shape == a.shape[:2] and image.dtype == np.uint8
    return image, report


@pytest.mark.parametrize("orientation", ("x", "y", "xy"))
def test_gradient_angle_and_contrast_inversion(orientation):
    y, x = np.mgrid[:32, :32]
    a = np.uint8({"x": x, "y": y, "xy": x + y}[orientation] * 3)
    out, r = measure(a)
    opposite, inv = measure(255 - a)
    assert out.any() and r["active_cells"] == 16
    assert r["raw_histogram_length"] == 16 * 9
    votes = np.array(r["orientation_votes"])
    if orientation == "x":
        assert votes[0] == pytest.approx(votes[-1])
        assert votes[1:-1].sum() == 0
    elif orientation == "y":
        assert votes[4] == pytest.approx(votes.sum())
    else:
        assert votes[1:3].sum() > 0.90 * votes.sum()
    np.testing.assert_allclose(votes, inv["orientation_votes"], rtol=1e-5, atol=0.01)
    np.testing.assert_array_equal(out, opposite)
    color, rc = measure(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR))
    np.testing.assert_array_equal(color, out)
    assert rc == r


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (24, 32), (13, 23)])
def test_flat_odd_and_tiny(shape):
    out, r = measure(np.full(shape, 128, np.uint8), bins=12)
    assert not out.any() and r["active_cells"] == r["total_gradient_vote"] == 0
    assert r["padding_wh"] == [0, 0]
    assert r["orientation_votes"] == [0] * 12


def test_native_votes_reference_partial_cells_and_limits():
    a = np.random.default_rng(197).integers(0, 256, (17, 25), dtype=np.uint8)
    saved = a.copy()
    out, r = measure(a, bins=6)
    native = cv2.HOGDescriptor(
        (8, 8), (8, 8), (8, 8), (8, 8), 6, 1, -1, 0, 0.2, False, 64, False
    )
    weights, bins = native.computeGradient(a, None, None)
    cells = np.zeros((3, 4, 6))
    for y, x, k in np.ndindex(weights.shape):
        cells[y // 8, x // 8, bins[y, x, k]] += weights[y, x, k]
    expected_peak = max(
        cells[y, x].max() / (min(8, 17 - y * 8) * min(8, 25 - x * 8))
        for y, x in np.ndindex((3, 4))
    )
    np.testing.assert_allclose(r["orientation_votes"], cells.sum(axis=(0, 1)))
    assert r["peak_cell_mean_vote"] == pytest.approx(expected_peak)
    assert r["cell_grid_wh"] == [4, 3] and r["partial_cells"] == 6
    assert r["total_gradient_vote"] == pytest.approx(float(weights.astype(float).sum()))
    assert out.any() and np.array_equal(a, saved)
    with pytest.raises(ValueError, match="100 万"):
        measure(np.zeros((1001, 1000), np.uint8))
    with pytest.raises(ValueError):
        measure(a, bins=13)
