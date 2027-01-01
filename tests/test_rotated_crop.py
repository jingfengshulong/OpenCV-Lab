import numpy as np
import pytest

from engine import run


def crop(a, **kwargs):
    params = dict(
        level=127, polarity="亮前景", scope="最大连通块", interpolation="最近邻"
    )
    report = {}
    return run(a, "rotated_crop", params | kwargs, report=report), report


def test_axis_crop_preserves_bgr_pixels_and_topmost_tie():
    a = np.zeros((25, 40, 3), np.uint8)
    source = np.random.default_rng(3).integers(140, 256, (5, 9, 3), dtype=np.uint8)
    a[:5, 4:13] = source
    a[15:20, 21:30] = 160
    b, r = crop(a)
    np.testing.assert_array_equal(b, source)
    np.testing.assert_allclose(
        r["input_to_output_2x3"], [[1, 0, -4], [0, 1, 0]], atol=1e-6
    )
    assert r["components"] == 2 and r["selected_pixels"] == 45
    inv, _ = crop(255 - a, polarity="暗前景")
    np.testing.assert_array_equal(inv, 255 - source)
    whole, r2 = crop(a, scope="全部前景")
    assert r2["selected_pixels"] == 90 and whole.shape[1] > source.shape[1]


def test_known_rotated_rect_and_sampling_independent_of_opencv_geometry():
    # Exact center coordinates: u=(4/5,3/5), v=(-3/5,4/5). Integer corners,
    # no half-pixel ties, so the whole output can be predicted by direct indexing.
    y, x = np.indices((60, 70))
    X, Y = x - 30, y - 20
    fg = (
        (4 * X + 3 * Y >= 0)
        & (4 * X + 3 * Y <= 125)
        & (-3 * X + 4 * Y >= 0)
        & (-3 * X + 4 * Y <= 50)
    )
    src = np.where(fg, 140 + (5 * x + 7 * y) % 100, 0).astype(np.uint8)
    b, r = crop(src)
    dy, dx = np.indices((11, 26))
    ix = np.rint(30 + (4 * dx - 3 * dy) / 5).astype(int)
    iy = np.rint(20 + (3 * dx + 4 * dy) / 5).astype(int)
    np.testing.assert_array_equal(b, src[iy, ix])
    np.testing.assert_allclose(
        r["source_corners_for_output_tl_tr_br_bl"],
        [[30, 20], [50, 35], [44, 43], [24, 28]],
        atol=1e-4,
    )
    assert r["angle_deg_image_xy"] == pytest.approx(36.8699, abs=0.001)
    assert r["output_wh"] == [26, 11] and r["coordinate_system"] == "pixel_centers"


def test_vertical_and_square_convention():
    a = np.zeros((18, 12), np.uint8)
    a[1:16, 1:6] = np.arange(75).reshape(15, 5) + 150
    b, r = crop(a)
    np.testing.assert_array_equal(b, np.rot90(a[1:16, 1:6]))
    assert r["angle_deg_image_xy"] == pytest.approx(90)
    square = a[1:6, 1:6]
    np.testing.assert_array_equal(crop(square)[0], square)


@pytest.mark.parametrize(
    "a,reason",
    [
        (np.zeros((4, 5), np.uint8), "没有前景"),
        (np.full((1, 1), 255, np.uint8), "过窄"),
        (np.eye(8, dtype=np.uint8) * 255, "过窄"),
    ],
)
def test_empty_and_degenerate(a, reason):
    with pytest.raises(ValueError, match=reason):
        crop(a)


def test_reject_oversized_diagonal_before_warp():
    a = np.zeros((256, 4096), np.uint8)
    for x in range(4096):
        y = x * 250 // 4095
        a[y : y + 5, x] = 255
    with pytest.raises(ValueError, match="4096"):
        crop(a)
