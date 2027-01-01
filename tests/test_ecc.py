"""Verify the direction with independent slicing and geometric landmarks."""

import cv2
import numpy as np
import pytest

from engine import advance_annotation, run
from operators import OPS


def compute(a, b, **changes):
    params = {p["key"]: p["default"] for p in OPS["ecc_align"]["params"]}
    report = {}
    out = run(a, "ecc_align", {**params, **changes}, b, report=report)
    return out, report


def canvas():
    rng = np.random.default_rng(73)
    a = np.zeros((132, 176, 3), np.uint8)
    for x, y, r, b, g, red in rng.integers(
        [15, 15, 2, 70, 70, 70], [160, 118, 10, 255, 255, 255], size=(80, 6)
    ):
        cv2.circle(
            a, (int(x), int(y)), int(r), (int(b), int(g), int(red)), -1, cv2.LINE_AA
        )
    return a


@pytest.mark.parametrize("motion", ["平移", "刚体", "仿射"])
def test_true_shift(motion):
    a = canvas()
    b = np.zeros_like(a)
    b[:-3, 4:] = a[3:, :-4]  # independent truth: (+4,-3); no registration/warp used
    c, d = compute(a, b, motion=motion)
    points = np.array([[20, 30, 1], [150, 90, 1], [83, 55, 1]])
    assert d["matrix_direction"] == "input_to_reference"
    assert np.max(abs(points @ np.array(d["matrix"]).T - points - [4, -3, 0])) < 0.09
    assert cv2.norm(c, b, cv2.NORM_L1) < cv2.norm(a, b, cv2.NORM_L1) * 0.03
    assert d["ecc"] > 0.99 and c.shape == a.shape


def test_rigid_and_affine_landmarks():
    a = canvas()
    p = np.float32([[30, 20], [142, 19], [66, 109]])
    for mode, target in [
        (
            "刚体",
            p
            @ np.array(
                [[np.cos(0.035), -np.sin(0.035)], [np.sin(0.035), np.cos(0.035)]]
            )
            + [1.3, 2.1],
        ),
        ("仿射", np.float32([[28, 22], [145, 22], [69, 106]])),
    ]:
        ref = cv2.warpAffine(
            a, cv2.getAffineTransform(p, np.float32(target)), a.shape[1::-1]
        )
        c, d = compute(a, ref, motion=mode)
        mapped = np.column_stack((p, np.ones(len(p)))) @ np.array(d["matrix"]).T
        assert np.max(abs(mapped[:, :2] - target)) < 0.13
        assert cv2.norm(c, ref, cv2.NORM_L1) < 0.06 * cv2.norm(a, ref, cv2.NORM_L1)


@pytest.mark.parametrize("ref", [None, np.zeros((42, 45), np.uint8)])
def test_reference_contract(ref):
    with pytest.raises(ValueError, match="参考图|两图尺寸不同"):
        compute(canvas(), ref)


@pytest.mark.parametrize("shape", [(20, 80), (1001, 1001)])
def test_bound(shape):
    a = np.empty(shape, np.uint8)
    with pytest.raises(ValueError, match="ECC 短边"):
        compute(a, a)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((132, 176), np.uint8),
        np.tile(np.arange(176, dtype=np.uint8), (132, 1)),
        (np.indices((132, 176)).sum(0) % 3 == 0).astype(np.uint8),
    ],
)
def test_ambiguous_texture_on_either_side(bad):
    a = canvas()
    for x, y in ((a, bad), (bad, a)):
        with pytest.raises(ValueError, match="纹理不足"):
            compute(x, y)


def test_nonconvergence_and_annotations():
    a = np.zeros((100, 100), np.uint8)
    cv2.circle(a, (20, 20), 8, 255, -1)
    with pytest.raises(ValueError, match="ECC 未收敛"):
        compute(a, np.flip(a).copy())
    with pytest.raises(ValueError, match="标记图"):
        advance_annotation("orb", "ecc_align", {})


@pytest.mark.parametrize("shift", [(0.5, -1.25), (300.5, -1.25), (0, 0)])
def test_complete_support_respects_backward_matrix(monkeypatch, shift):
    a = canvas()
    backward = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    # Isolate resampling and overlap from convergence/initialization.
    monkeypatch.setattr(cv2, "findTransformECC", lambda *args: (0.91, backward))
    out, report = compute(a, a)
    expected = cv2.warpAffine(
        a, backward, a.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    np.testing.assert_array_equal(out, expected)
    if shift[0] > a.shape[1]:
        assert not out.any()
        assert report["valid_pixels"] == report["coverage"] == 0
        assert all(
            report[k] is None
            for k in ("mae_gray", "mse_gray", "rmse_gray", "psnr_gray_db")
        )
        return
    if shift == (0, 0):
        assert (
            report["valid_pixels"] == np.prod(a.shape[:2]) and report["coverage"] == 1
        )
        assert report["mae_gray"] == report["mse_gray"] == report["rmse_gray"] == 0
        assert report["psnr_gray_db"] is None
        return
    # Input sample at (x+0.5,y-1.25): exclude rightmost column and first two rows.
    err = (
        cv2.cvtColor(expected, cv2.COLOR_BGR2GRAY).astype(float)
        - cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    )[2:, :-1]
    assert report["valid_pixels"] == err.size
    assert report["coverage"] == pytest.approx(err.size / np.prod(a.shape[:2]))
    mse = np.mean(err**2)
    for field, value in [
        ("mae_gray", abs(err).mean()),
        ("mse_gray", mse),
        ("rmse_gray", np.sqrt(mse)),
        ("psnr_gray_db", 10 * np.log10(255**2 / mse)),
    ]:
        assert report[field] == pytest.approx(value)
