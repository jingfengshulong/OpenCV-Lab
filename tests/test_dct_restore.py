import json
import math

import cv2
import numpy as np
import pytest

from dct_restore_ops import dct8_blocks
from engine import run


def measure(a, x=3, y=3):
    r = {}
    out = run(a, "dct_restore", dict(keep_x=x, keep_y=y), report=r)
    json.dumps(r, allow_nan=False)
    assert out.shape == a.shape and out.dtype == np.uint8
    err = out.astype(np.float64) - a
    assert r["mae"] == pytest.approx(np.mean(np.abs(err)))
    mse = np.mean(err**2)
    assert r["mse"] == pytest.approx(mse)
    assert (
        r["psnr_db"] == pytest.approx(10 * math.log10(255**2 / mse))
        if mse
        else r["psnr_db"] is None
    )
    energy = np.asarray(r["coefficient_energy_fraction_yx"])
    assert energy.shape == (8, 8)
    assert np.isfinite(energy).all() and np.all(energy >= 0)
    fraction = r["retained_energy_fraction"]
    if fraction is None:
        assert not energy.any()
    else:
        assert energy.sum() == pytest.approx(1)
        assert energy[:y, :x].sum() == pytest.approx(fraction)
    return out, r


@pytest.mark.parametrize("shape", [(1, 1), (9, 17), (24, 16), (11, 7, 3)])
def test_full_retention(shape):
    a = np.random.default_rng(5).integers(0, 256, size=shape, dtype=np.uint8)
    out, r = measure(a, 8, 8)
    np.testing.assert_array_equal(out, a)
    assert r["retained_coefficients"] == r["total_coefficients"]
    assert r["padded_wh"] == [(shape[1] + 7) // 8 * 8, (shape[0] + 7) // 8 * 8]
    assert r["retained_energy_fraction"] == pytest.approx(1) and r["psnr_db"] is None


@pytest.mark.parametrize("value", [0, 20, 255])
@pytest.mark.parametrize("color", [False, True])
def test_constant_dc(value, color):
    a = np.full((11, 17), value, np.uint8)
    if color:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        a[:, :, 1] = value // 2
    out, r = measure(a, 1, 1)
    np.testing.assert_array_equal(out, a)
    count = 6 * (3 if color else 1)
    assert r["block_count"] == 6 and r["retained_coefficients"] == count
    assert r["total_coefficients"] == count * 64
    if value == 0:
        assert r["retained_energy_fraction"] is None
    else:
        assert r["retained_energy_fraction"] == pytest.approx(1)
        expected = np.zeros((8, 8))
        expected[0, 0] = 1
        np.testing.assert_allclose(
            r["coefficient_energy_fraction_yx"], expected, atol=1e-12
        )


def test_x_y_are_not_swapped():
    row = np.array([0, 254] * 4, np.uint8)
    a = np.tile(row, (8, 1))
    horizontal, wide = measure(a, 8, 1)
    vertical, narrow = measure(a, 1, 8)
    np.testing.assert_array_equal(horizontal, a)
    np.testing.assert_array_equal(vertical, np.full_like(a, 127))
    assert narrow["retained_energy_fraction"] == pytest.approx(0.5)
    out, transposed = measure(a.T.copy(), 1, 8)
    np.testing.assert_array_equal(out, a.T)
    energy = np.asarray(wide["coefficient_energy_fraction_yx"])
    assert np.max(energy[1:, :]) < 1e-12 and energy[0, 1:].sum() == pytest.approx(0.5)
    np.testing.assert_array_equal(
        wide["coefficient_energy_fraction_yx"], narrow["coefficient_energy_fraction_yx"]
    )
    np.testing.assert_allclose(
        transposed["coefficient_energy_fraction_yx"], energy.T, atol=1e-7
    )


def test_batched_dct_matches_native():
    blocks = np.random.default_rng(1).normal(size=(11, 8, 8)).astype(np.float32)
    coeff = dct8_blocks(blocks)
    reference = np.stack([cv2.dct(b) for b in blocks])
    np.testing.assert_allclose(coeff, reference, atol=2e-6)
    np.testing.assert_allclose(dct8_blocks(coeff, inverse=True), blocks, atol=2e-6)


def test_retention_matches_native_blockwise():
    a = np.random.default_rng(2).integers(0, 256, (13, 19, 3), dtype=np.uint8)
    out, r = measure(a, 4, 2)
    padded = cv2.copyMakeBorder(a, 0, 3, 0, 5, cv2.BORDER_REPLICATE)
    ref = padded.copy()
    total, kept = 0.0, 0.0
    energy = np.zeros((8, 8), np.float64)
    for c in range(3):
        for y in (0, 8):
            for x in (0, 8, 16):
                coeff = cv2.dct(padded[y : y + 8, x : x + 8, c].astype(np.float64))
                energy += coeff**2
                total += np.sum(coeff**2)
                coeff[2:, :] = coeff[:, 4:] = 0
                kept += np.sum(coeff**2)
                ref[y : y + 8, x : x + 8, c] = np.uint8(
                    np.rint(np.clip(cv2.idct(coeff), 0, 255))
                )
    np.testing.assert_array_equal(out, ref[:13, :19])
    assert r["retained_energy_fraction"] == pytest.approx(kept / total, rel=1e-6)
    assert r["retained_coefficients"] == 6 * 3 * 4 * 2
    np.testing.assert_allclose(
        r["coefficient_energy_fraction_yx"], energy / total, atol=1e-7
    )


def test_checkerboard_has_high_frequency_in_both_axes():
    y, x = np.mgrid[:16, :16]
    a = np.uint8(254 * ((x + y) % 2))
    _, full = measure(a, 8, 8)
    _, low = measure(a, 2, 2)
    energy = np.asarray(full["coefficient_energy_fraction_yx"])
    assert energy[0, 0] == pytest.approx(0.5)
    assert energy[1:, 1:].sum() == pytest.approx(0.5)
    assert energy[7, 7] > 0.3 and low["retained_energy_fraction"] < 0.51
    assert (
        low["coefficient_energy_fraction_yx"] == full["coefficient_energy_fraction_yx"]
    )


def test_caps_and_invalid_parameters():
    with pytest.raises(ValueError, match="150 万"):
        # Original below the cap, padded grid above it.
        measure(np.broadcast_to(np.uint8(0), (1201, 1241)))
    with pytest.raises(ValueError):
        measure(np.zeros((8, 8), np.uint8), 0, 1)
    with pytest.raises(ValueError):
        measure(np.zeros((8, 8), np.uint8), 1, 9)
