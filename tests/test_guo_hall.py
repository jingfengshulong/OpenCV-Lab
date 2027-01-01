import cv2
import numpy as np
import pytest

from engine import run


def thin(a, limit=64, level=127, polarity="亮前景"):
    r = {}
    b = run(a, "guo_hall", dict(limit=limit, level=level, polarity=polarity), report=r)
    return b, r


def topology(a):
    # Independent labelling of the raster and padded complement, not of contours.
    fg = np.pad((a != 0).astype(np.uint8), 1)
    return (
        cv2.connectedComponents(fg, connectivity=8)[0] - 1,
        cv2.connectedComponents(1 - fg, connectivity=4)[0] - 2,
    )


@pytest.mark.parametrize(
    "shape,pts,iterations",
    [
        ((2, 2), [(0, 1)], 2),
        ((3, 5), [(1, 1), (1, 2), (1, 3)], 2),
        ((4, 6), [(1, 2), (1, 3), (1, 4)], 3),
        ((5, 5), [(2, 2)], 3),
    ],
)
def test_padded_solid_rectangle_phase_order(shape, pts, iterations):
    mask = np.full(shape, 128, np.uint8)
    out, r = thin(mask)
    expected = np.zeros(shape, np.uint8)
    for y, x in pts:
        expected[y, x] = 255
    np.testing.assert_array_equal(out, expected)
    assert r["converged"] and r["iterations"] == iterations
    inverse, r2 = thin(255 - mask, polarity="暗前景")
    np.testing.assert_array_equal(inverse, out)
    assert all(r2[k] == v for k, v in r.items() if k != "params")
    assert not thin(mask, level=128)[0].any()


def test_all_small_masks_preserve_topology_and_endpoints():
    for bits in range(512):
        mask = (
            np.array([(bits >> i) & 1 for i in range(9)], np.uint8).reshape(3, 3) * 255
        )
        out, r = thin(mask)
        assert r["converged"] and topology(mask) == topology(out), bits
        assert (out <= mask).all()
        neighbors = cv2.filter2D(
            mask // 255,
            cv2.CV_16S,
            np.ones((3, 3), np.int16),
            borderType=cv2.BORDER_CONSTANT,
        )
        endpoints = (mask == 255) & (neighbors <= 2)  # counts include center
        assert (out[endpoints] == 255).all(), bits


def test_lines_nested_ring_island_and_diagonal_bridge():
    diag = np.eye(16, dtype=np.uint8) * 255
    assert np.array_equal(thin(diag)[0], diag)
    line = np.full((1, 12), 255, np.uint8)
    assert np.array_equal(thin(line)[0], line)
    mask = np.zeros((48, 52), np.uint8)
    mask[:36, :36] = 255
    mask[5:31, 5:31] = 0
    mask[12:16, 12:16] = 255
    mask[36:45, 36:45] = 255  # only connected diagonally to ring
    out, r = thin(mask)
    assert topology(mask) == topology(out) == (2, 1)
    assert r["retained_pixels"] == np.count_nonzero(out) < r["input_pixels"]
    assert np.array_equal(thin(out)[0], out)


def test_iteration_and_work_caps_are_not_stability_certificates():
    mask = np.full((5, 5), 255, np.uint8)
    two, r = thin(mask, limit=2)
    assert np.count_nonzero(two) == 1  # stable shape, but no unchanged round yet
    assert (r["iterations"], r["converged"], r["stop_reason"]) == (
        2,
        False,
        "iteration_limit",
    )
    _, r = thin(np.full((1000, 1000), 255, np.uint8))
    assert r["iterations"] == r["effective_limit"] == 16
    assert not r["converged"] and r["stop_reason"] == "work_budget"
    with pytest.raises(ValueError, match="100 万"):
        thin(np.zeros((1000, 1001), np.uint8))
