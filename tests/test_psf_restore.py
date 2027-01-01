"""Independent circular Fourier reference and practical stability checks."""

import numpy as np
import pytest

from engine import export, run, validate


def apply(a, **changes):
    p = dict(mode="运动线段", size=5, angle=0, k=0.01)
    p.update(changes)
    return run(a, "psf_restore", p)


def circular_oracle(a, support, k):
    h, w = a.shape[:2]
    impulse = np.zeros((h, w), float)
    for y, x in support:
        impulse[y % h, x % w] += 1 / len(support)
    otf = np.fft.fft2(impulse)
    g = otf.conj() / (abs(otf) ** 2 + k)
    g[0, 0] = 1
    if a.ndim == 3:
        g = g[..., None]
    return np.clip(
        np.rint(np.fft.ifft2(np.fft.fft2(a, axes=(0, 1)) * g, axes=(0, 1)).real), 0, 255
    ).astype(np.uint8)


@pytest.mark.parametrize("h,w", [(37, 46), (40, 55)])
@pytest.mark.parametrize(
    "mode,angle,support",
    [
        ("运动线段", 0, [(0, i) for i in range(-2, 3)]),
        ("运动线段", 90, [(i, 0) for i in range(-2, 3)]),
        (
            "散焦圆盘",
            57,
            [(y, x) for y in range(-2, 3) for x in range(-2, 3) if y * y + x * x <= 4],
        ),
    ],
)
def test_matches_independent_fft_on_color_and_compiled_script(
    h, w, mode, angle, support
):
    a = np.random.default_rng(12).integers(80, 160, size=(h, w, 3), dtype=np.uint8)
    params = dict(mode=mode, angle=angle, size=5, k=0.03)
    out = apply(a, **params)
    np.testing.assert_allclose(out, circular_oracle(a, support, 0.03), rtol=0, atol=1)
    module = {"__name__": "offline"}
    exec(export("psf_restore", params), module)
    np.testing.assert_array_equal(module["process"](a), out)


def test_circular_blur_and_noise_tradeoff():
    y, x = np.indices((80, 101))
    clean = (65 + 70 * ((x // 9 + y // 13) % 2) + 40 * (np.sin(x / 5) > 0)).astype(
        np.uint8
    )
    obs = np.rint(
        sum(np.roll(clean.astype(float), i, axis=1) for i in range(-2, 3)) / 5
    ).astype(np.uint8)

    def mse(a, b):
        return np.mean((a.astype(float) - b) ** 2)

    assert mse(apply(obs, k=0.005), clean) < 0.25 * mse(obs, clean)
    flat = np.full((67, 91), 119, np.uint8)
    np.testing.assert_array_equal(apply(flat), flat)
    noisy = (flat + np.random.default_rng(19).normal(0, 4, flat.shape)).astype(np.uint8)
    assert apply(noisy, k=0.2).std() < apply(noisy, k=0.001).std() / 3
    for k in [0.001, 0.5]:
        np.testing.assert_array_equal(apply(clean, size=1, k=k), clean)


def test_bounds_before_dft():
    with pytest.raises(ValueError, match="短边"):
        apply(np.zeros((3, 9), np.uint8))
    with pytest.raises(ValueError, match="100 万"):
        apply(np.zeros((1000, 1001), np.uint8))
    for k in [0, -0.03, 0.8]:
        with pytest.raises(ValueError):
            validate("psf_restore", dict(mode="运动线段", size=5, angle=0, k=k))
