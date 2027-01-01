import cv2
import numpy as np
import pytest

from engine import advance_annotation, run, validate_recipe
from standard_ops import corners


def crossing(x0=35.28, y0=31.69, shape=(72, 90)):
    # Continuous soft checker crossing, sampled at pixel centers.
    y, x = np.indices(shape)
    return np.rint(
        127.5 + 120 * np.tanh((x - x0) / 1.3) * np.tanh((y - y0) / 1.3)
    ).astype(np.uint8)


@pytest.mark.parametrize(
    "radius,iterations,eps", [(2, 1, 0.1), (5, 30, 0.01), (7, 60, 0.001)]
)
def test_native_xy_overlay_and_known_crossing(radius, iterations, eps):
    a = crossing()
    seeds = cv2.goodFeaturesToTrack(a, 120, 0.03, 12)
    expected = cv2.cornerSubPix(
        a,
        seeds.copy(),
        (radius, radius),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, eps),
    )
    image, data = corners(a, 120, 0.03, 12, "亚像素", radius, iterations, eps)
    assert data["subpixel_count"] == data["corner_count"] == 1
    p = data["corners"][0]
    np.testing.assert_array_equal(p["initial_xy"], seeds[0, 0])
    np.testing.assert_array_equal(p["final_xy"], expected[0, 0])
    assert p["subpixel_used"] and p["shift_px"] == data["max_shift_px"]
    assert p["shift_px"] == pytest.approx(np.linalg.norm(expected[0, 0] - seeds[0, 0]))
    if iterations > 1:
        assert np.linalg.norm(expected[0, 0] - [35.28, 31.69]) < 0.08
    canvas = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    cv2.circle(
        canvas,
        tuple(np.rint(expected[0, 0]).astype(int)),
        5,
        (125, 30, 255),
        2,
        cv2.LINE_AA,
    )
    np.testing.assert_array_equal(canvas, image)


def test_legacy_recipe_default_pixels_and_bounded_details():
    params = dict(count=800, quality=0.01, distance=1)
    seeds_image = np.random.default_rng(15).integers(
        256, size=(160, 180, 3), dtype=np.uint8
    )
    canvas = seeds_image.copy()
    pts = cv2.goodFeaturesToTrack(
        cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY), 800, 0.01, 1
    )
    for x, y in pts.reshape(-1, 2):
        cv2.circle(canvas, (round(x), round(y)), 5, (125, 30, 255), 2, cv2.LINE_AA)
    recipe = {
        "version": 1,
        "steps": [{"op": "corners", "enabled": True, "params": params}],
    }
    migrated = validate_recipe(recipe)[0]["params"]
    data = {}
    np.testing.assert_array_equal(
        run(seeds_image, "corners", migrated, report=data), canvas
    )
    np.testing.assert_array_equal(run(seeds_image, "corners", params), canvas)
    assert len(data["corners"]) == 100 and data["corner_count"] == len(pts) > 100
    assert data["subpixel_count"] == 0 and data["max_shift_px"] == 0
    assert advance_annotation(None, "corners", params) == "corners"
    with pytest.raises(ValueError):
        validate_recipe(
            {
                "version": 1,
                "steps": [{**recipe["steps"][0], "params": {**params, "radius": 7}}],
            }
        )


@pytest.mark.parametrize(
    "a",
    [
        crossing(3.2, 4.3),
        crossing(5, 5, shape=(12, 12)),
        np.ones((1, 1), np.uint8),
        np.full((50, 50), 170, np.uint8),
    ],
)
def test_border_and_tiny_preserve_seeds_flat_empty(a):
    reference, raw = corners(a, 120, 0.03, 12)
    out, sub = corners(a, 120, 0.03, 12, "亚像素")
    np.testing.assert_array_equal(reference, out)
    assert sub == raw and sub["subpixel_count"] == 0
    assert sub["corner_count"] == (1 if a.max() != a.min() else 0)
    assert sub["max_shift_px"] == (0 if sub["corner_count"] else None)
