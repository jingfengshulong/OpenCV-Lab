"""Independent impulse footprints and invariants for centered uniform PSFs."""

import numpy as np
import pytest

from engine import export, run, validate
from operators import OPS


def params(**edits):
    return {**{p["key"]: p["default"] for p in OPS["psf_blur"]["params"]}, **edits}


@pytest.mark.parametrize(
    "mode,angle,support",
    [
        ("运动线段", 0, [(0, x) for x in range(-2, 3)]),
        ("运动线段", 90, [(y, 0) for y in range(-2, 3)]),
        ("运动线段", 45, [(-1, -1), (0, 0), (1, 1)]),
        ("运动线段", 135, [(-1, 1), (0, 0), (1, -1)]),
        (
            "散焦圆盘",
            76,
            [(y, x) for y in range(-2, 3) for x in range(-2, 3) if y * y + x * x <= 4],
        ),
    ],
)
def test_impulse_and_true_kernel_report(mode, angle, support):
    a = np.zeros((27, 29, 3), np.uint8)
    a[13, 14] = [65, 130, 195]
    oracle = np.zeros_like(a)
    for y, x in support:
        oracle[13 + y, 14 + x] = np.rint(a[13, 14].astype(float) / len(support))
    p = params(mode=mode, size=5, angle=angle)
    report = {}
    out = run(a, "psf_blur", p, report=report)
    np.testing.assert_array_equal(out, oracle)
    assert sum(row.count("1") for row in report["support_rows"]) == len(support)
    assert {
        (y - 2, x - 2)
        for y, row in enumerate(report["support_rows"])
        for x, v in enumerate(row)
        if v == "1"
    } == set(support)
    assert report["anchor_xy"] == [2, 2] and report["weight"] == 1 / len(support)
    script = {"__name__": "independent"}
    exec(export("psf_blur", p), script)
    image, stats = script["process_data"](a)
    np.testing.assert_array_equal(image, oracle)
    assert stats["1"] == report


@pytest.mark.parametrize("mode", ["运动线段", "散焦圆盘"])
def test_identity_gray_large_kernel_borders_and_centered_support(mode):
    a = np.arange(45, dtype=np.uint8).reshape(5, 9)
    p = params(mode=mode, size=1, angle=37)
    b = run(a, "psf_blur", p)
    np.testing.assert_array_equal(a, b)
    assert not np.shares_memory(a, b)
    # Larger-than-image centered support; reflected padding preserves constants.
    for angle in [0, 16, 87, 110, 177]:
        report = {}
        mono = np.full((4, 7), 201, np.uint8)
        np.testing.assert_array_equal(
            run(mono, "psf_blur", dict(p, size=31, angle=angle), report=report), mono
        )
        rows = report["support_rows"]
        assert rows == [r[::-1] for r in reversed(rows)]
        assert report["weight"] * report["support_pixels"] == pytest.approx(1)


@pytest.mark.parametrize(
    "edits",
    [dict(size=0), dict(size=32), dict(size=4), dict(angle=180), dict(mode="点状")],
)
def test_invalid_psf_params(edits):
    with pytest.raises(ValueError):
        validate("psf_blur", params(**edits))
