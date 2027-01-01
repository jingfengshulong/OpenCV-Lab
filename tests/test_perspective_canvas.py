"""Independent coordinates, exact old schema and bounds for four-point rectification."""

import cv2
import numpy as np
import pytest

from engine import export, run, validate
from operators import OPS


def corners(points):
    return {
        f"{axis}{i}": v
        for i, pt in enumerate(points, 1)
        for axis, v in zip(("x", "y"), pt)
    }


def current(params, **options):
    return {
        **{p["key"]: p["default"] for p in OPS["perspective"]["params"]},
        **params,
        **options,
    }


BOX = corners([(10, 20), (70, 20), (70, 50), (10, 50)])


@pytest.mark.parametrize("color", [False, True])
def test_auto_exact_inclusive_slice_and_custom_endpoints(color):
    a = np.random.default_rng(23).integers(
        0, 256, (101, 101, 3) if color else (101, 101), dtype=np.uint8
    )
    out = run(a, "perspective", current(BOX, canvas="按边长估计"))
    assert np.array_equal(out, a[20:51, 10:71])
    params = current(BOX, canvas="指定尺寸", out_w=31, out_h=16)
    expected = a[20:51:2, 10:71:2]
    code = {"__name__": "export_test"}
    exec(export("perspective", params), code)
    for result in (run(a, "perspective", params), code["process"](a)):
        assert np.array_equal(result, expected)


def test_auto_uses_longer_edges_independently_and_preserves_vertices():
    a = np.arange(101 * 101, dtype=np.int32).reshape(101, 101).astype(np.uint8)
    points = [(20, 10), (60, 10), (80, 60), (15, 74)]
    op = current(corners(points), canvas="按边长估计")
    out = run(a, "perspective", op)
    # bottom spans hypot(65,14)=66.49 and left spans hypot(5,64)=64.20.
    assert out.shape == (65, 67)
    assert [out[0, 0], out[0, -1], out[-1, -1], out[-1, 0]] == [
        a[y, x] for x, y in points
    ]


def test_legacy_schema_defaults_and_identical_old_warp():
    raw = corners([(12.25, 8), (87.75, 8), (100, 100), (0, 100)])
    a = np.random.default_rng(16).integers(256, size=(67, 109), dtype=np.uint8)
    src = (
        np.float32([[12.25, 8], [87.75, 8], [100, 100], [0, 100]])
        * np.float32([108, 66])
        / 100
    )
    dst = np.float32([[0, 0], [108, 0], [108, 66], [0, 66]])
    expected = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (109, 67))
    assert validate("perspective", raw) == current(raw)
    np.testing.assert_array_equal(run(a, "perspective", raw), expected)
    for bad in (
        {**raw, "canvas": "指定尺寸"},
        {**raw, "typo": 1},
        {k: v for k, v in raw.items() if k != "y4"},
    ):
        with pytest.raises(ValueError, match="参数缺失"):
            validate("perspective", bad)


def test_resource_checks_before_warp(monkeypatch):
    def no_warp(*args, **kwargs):
        pytest.fail("Oversized destination was not rejected before allocation")

    monkeypatch.setattr(cv2, "warpPerspective", no_warp)
    with pytest.raises(ValueError, match="4,194,304"):
        run(
            np.zeros((101, 101), np.uint8),
            "perspective",
            current(BOX, canvas="指定尺寸", out_w=4096, out_h=1025),
        )
    # A thin diagonal strip in a valid source has an edge longer than 4096 px.
    with pytest.raises(ValueError, match="4096"):
        run(
            np.zeros((1000, 4096), np.uint8),
            "perspective",
            current(
                corners([(0, 0), (100, 99), (100, 100), (0, 1)]), canvas="按边长估计"
            ),
        )
