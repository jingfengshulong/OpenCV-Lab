"""Boundary-pixel oracle using explicit neighbours and all pairwise point distances."""

import numpy as np
import pytest

from engine import run
from operators import OPS


def compare(a, b, **changes):
    opts = {p["key"]: p["default"] for p in OPS["mask_boundary"]["params"]}
    data = {}
    out = run(a, "mask_boundary", {**opts, **changes}, b, report=data)
    return out, data


def outline(mask):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return np.array(
        [
            (y, x)
            for y, x in zip(ys, xs)
            if any(
                not (0 <= j < h and 0 <= i < w and mask[j, i])
                for j, i in [(y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)]
            )
        ]
    )


def test_asymmetric_holes_frame_and_bruteforce_distances():
    pred = np.zeros((16, 25), np.uint8)
    pred[:11, :9] = pred[5, 23] = 255
    ref = np.zeros_like(pred)
    ref[1:12, 1:10] = 255
    ref[4:8, 4:7] = 0
    p, t = outline(pred), outline(ref)
    diff = np.linalg.norm(p[:, None] - t[None, :], axis=2)
    x, y = diff.min(1), diff.min(0)
    out, r = compare(pred, ref, tolerance=1)
    assert (r["pred_edge_px"], r["ref_edge_px"]) == (len(p), len(t))
    assert r["hausdorff_px"] == pytest.approx(max(x.max(), y.max()))
    assert r["hd95_px"] == pytest.approx(
        max(np.percentile(x, 95), np.percentile(y, 95)), abs=1e-5
    )
    assert r["symmetric_mean_px"] == pytest.approx((x.mean() + y.mean()) / 2)
    assert r["pred_within"] == pytest.approx((x <= 1).mean())
    assert r["ref_within"] == pytest.approx((y <= 1).mean())
    expected = np.full((*pred.shape, 3), (44, 40, 36), np.uint8)
    for pts, color in [
        (p, (32, 140, 255)),
        (t, (235, 143, 49)),
        (np.array(sorted(set(map(tuple, p)) & set(map(tuple, t)))), (118, 190, 55)),
    ]:
        expected[pts[:, 0], pts[:, 1]] = color
    np.testing.assert_array_equal(out, expected)


def test_even_tolerance_inclusive_and_polarity():
    a = np.zeros((9, 18), np.uint8)
    a[1, 2] = 170
    b = np.full((9, 18, 3), 255, np.uint8)
    b[4, 6] = 128
    out, r = compare(a, b, ref_side="暗前景", level=169, ref_level=128, tolerance=5)
    assert r["pred_edge_px"] == r["ref_edge_px"] == 1
    assert r["hausdorff_px"] == r["hd95_px"] == r["symmetric_mean_px"] == 5
    assert r["pred_within"] == r["ref_within"] == 1
    out2, r2 = compare(a, b, ref_side="暗前景", level=169, ref_level=128, tolerance=4)
    np.testing.assert_array_equal(out, out2)
    assert r2["pred_within"] == r2["ref_within"] == 0


@pytest.mark.parametrize("fill", [0, 255])
def test_empty_undefined_and_full_frame(fill):
    a = np.full((8, 12), fill, np.uint8)
    _, r = compare(a, np.zeros_like(a))
    assert r["pred_edge_px"] == (36 if fill else 0)
    assert r["ref_edge_px"] == 0
    assert all(
        r[k] is None
        for k in (
            "hd95_px",
            "hausdorff_px",
            "symmetric_mean_px",
            "pred_within",
            "ref_within",
        )
    )


def test_identical_boundary_zero_and_shape_budget():
    a = np.full((6, 7), 255, np.uint8)
    _, r = compare(a, a, tolerance=0)
    assert r["hausdorff_px"] == r["symmetric_mean_px"] == 0
    assert r["pred_within"] == r["ref_within"] == 1
    for ref, msg in [(a.T, "尺寸不同"), (None, "参考图")]:
        with pytest.raises(ValueError, match=msg):
            compare(a, ref)
    big = np.zeros((1001, 1500), np.uint8)
    with pytest.raises(ValueError, match="150 万"):
        compare(big, big)
