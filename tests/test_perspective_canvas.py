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


@pytest.mark.parametrize("shape", [(2, 2), (19, 33), (19, 33, 3)])
@pytest.mark.parametrize(
    "interp,flag",
    [
        ("最近邻", cv2.INTER_NEAREST),
        ("线性", cv2.INTER_LINEAR),
        ("三次", cv2.INTER_CUBIC),
        ("Lanczos", cv2.INTER_LANCZOS4),
    ],
)
@pytest.mark.parametrize(
    "edge,border",
    [
        ("填黑", cv2.BORDER_CONSTANT),
        ("复制", cv2.BORDER_REPLICATE),
    ],
)
def test_sampling_matches_native_and_independent_export(
    shape, interp, flag, edge, border
):
    rng = np.random.default_rng(403)
    a = rng.choice(np.array([0, 37, 255], np.uint8), size=shape)
    h, w = shape[:2]
    # A 2x2 input has exactly one square pixel of quad area.
    source = (
        [(0, 0), (100, 0), (100, 100), (0, 100)]
        if h == 2
        else [(0, 0), (100, 0), (87.5, 100), (0, 75)]
    )
    params = current(
        corners(source), canvas="指定尺寸", out_w=41, out_h=27, interp=interp, edge=edge
    )
    src = np.float32([[x * (w - 1) / 100, y * (h - 1) / 100] for x, y in source])
    dst = np.float32([(0, 0), (40, 0), (40, 26), (0, 26)])
    mat = cv2.getPerspectiveTransform(src, dst)
    expected = cv2.warpPerspective(a, mat, (41, 27), flags=flag, borderMode=border)
    code = {"__name__": "independent"}
    exec(export("perspective", params), code)
    for actual in [run(a, "perspective", params), code["process"](a)]:
        np.testing.assert_array_equal(actual, expected)
    if interp == "最近邻":
        assert set(np.unique(expected)) <= {0, 37, 255}
    if interp in ("三次", "Lanczos"):
        opposite = cv2.BORDER_REPLICATE if edge == "填黑" else cv2.BORDER_CONSTANT
        assert not np.array_equal(
            expected,
            cv2.warpPerspective(a, mat, (41, 27), flags=flag, borderMode=opposite),
        )


@pytest.mark.parametrize("canvas", ["输入尺寸", "按边长估计", "指定尺寸"])
def test_previous_canvas_recipe_keeps_pixels_and_rejects_partial_sampling(canvas):
    a = np.zeros((17, 31), np.uint8)
    a[:, 12:] = 255
    old = {**BOX, "canvas": canvas, "out_w": 43, "out_h": 21}
    assert validate("perspective", old) == current(old)
    src = np.float32([[3, 3.2], [21, 3.2], [21, 8], [3, 8]])
    w, h = {"输入尺寸": (31, 17), "按边长估计": (19, 6), "指定尺寸": (43, 21)}[canvas]
    dst = np.float32([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])
    expected = cv2.warpPerspective(a, cv2.getPerspectiveTransform(src, dst), (w, h))
    np.testing.assert_array_equal(run(a, "perspective", old), expected)
    for bad in [
        {**old, "edge": "复制"},
        {**old, "interp": "三次"},
        {**old, "unknown": 1},
    ]:
        with pytest.raises(ValueError, match="参数缺失"):
            validate("perspective", bad)
    for bad in [current(old, interp="区域"), current(old, edge="透明")]:
        with pytest.raises(ValueError, match="取值"):
            validate("perspective", bad)
