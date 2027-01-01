"""Known pixel counts, amplitude/rounding oracle and offline reproducibility."""

import numpy as np
import pytest

from engine import export, run, validate
from operators import OPS


def params(**edits):
    return {**{p["key"]: p["default"] for p in OPS["seeded_noise"]["params"]}, **edits}


@pytest.mark.parametrize("color", [False, True])
def test_gaussian_matches_full_array_oracle_across_strips(color):
    size = (259, 21, 3) if color else (259, 21)
    a = np.resize(np.array([3, 127, 248, 251], np.uint8), size)
    before = a.copy()
    normal = np.random.Generator(np.random.PCG64(19)).standard_normal(
        size, dtype=np.float32
    )
    oracle = np.clip(np.rint(before.astype(np.float32) + normal * 36), 0, 255).astype(
        np.uint8
    )
    p = params(seed=19, sigma=36)
    b = run(a, "seeded_noise", p)
    assert np.array_equal(a, before) and np.array_equal(b, oracle)
    assert np.any(b == 0) and np.any(b == 255)
    assert not np.array_equal(b, run(a, "seeded_noise", dict(p, seed=20)))
    script = {"__name__": "offline_check"}
    exec(export("seeded_noise", p), script)
    np.testing.assert_array_equal(script["process"](a), b)


@pytest.mark.parametrize("color", [False, True])
def test_pepper_unique_locations_counts_and_shared_channels(color):
    a = np.full((7, 10, 3) if color else (7, 10), 83, np.uint8)
    p = params(mode="椒盐", percent=25, seed=77)
    # 70 * 25% = 17.5; half-up to 18, exactly 9 of each polarity.
    b = run(a, "seeded_noise", p)
    mono = b[:, :, 0] if color else b
    if color:
        assert np.all(b == mono[:, :, None])
    assert np.unique(mono, return_counts=True)[1].tolist() == [9, 52, 9]
    assert np.all(a == 83)
    assert np.array_equal(b, run(a, "seeded_noise", dict(p, sigma=97)))
    assert not np.array_equal(b, run(a, "seeded_noise", dict(p, seed=76)))
    # Full replacement on odd count: extra white pixel, no unselected sites.
    x = run(a[:3, :3], "seeded_noise", dict(p, percent=100))
    assert np.unique(x[:, :, :1] if color else x, return_counts=True)[1].tolist() == [
        4,
        5,
    ]


@pytest.mark.parametrize("mode", ["高斯", "椒盐"])
def test_noop_is_independent_copy(mode):
    a = np.arange(83, dtype=np.uint8)[None, ::2]
    b = run(a, "seeded_noise", params(mode=mode, sigma=0, percent=0))
    assert np.array_equal(b, a) and not np.shares_memory(b, a)


@pytest.mark.parametrize(
    "edit",
    [
        dict(seed=-1),
        dict(seed=65536),
        dict(seed=True),
        dict(seed=1.5),
        dict(percent=101),
        dict(sigma=-1),
        dict(mode="其他"),
    ],
)
def test_noise_rejects_bad_params(edit):
    with pytest.raises(ValueError):
        validate("seeded_noise", params(**edit))
