import numpy as np
import pytest

from engine import run


def measure(a, area=0, connect="4", level=127):
    report = {}
    out = run(
        a, "components", dict(level=level, area=area, connect=connect), report=report
    )
    return out, report


@pytest.mark.parametrize(
    "connect,area,expected",
    [
        ("4", 1, [[(0, 0), (1, 0), (1, 1)], [(2, 2), (2, 3)], [(5, 0)], [(5, 2)]]),
        ("4", 2, [[(0, 0), (1, 0), (1, 1)], [(2, 2), (2, 3)]]),
        ("8", 1, [[(0, 0), (1, 0), (1, 1), (2, 2), (2, 3)], [(5, 0)], [(5, 2)]]),
        ("8", 6, []),
    ],
)
def test_pixel_geometry_and_legacy_colors(connect, area, expected):
    a = np.array(
        [
            [255, 255, 0, 0, 0, 255],
            [127, 255, 0, 0, 0, 0],
            [0, 0, 128, 0, 0, 255],
            [0, 0, 255, 0, 0, 0],
        ],
        np.uint8,
    )
    out, r = measure(a, area=area, connect=connect)
    assert (r["foreground_pixels"], r["retained_count"], r["retained_pixels"]) == (
        7,
        len(expected),
        sum(map(len, expected)),
    )
    assert len(r["components"]) == len(expected) and not r["truncated"]
    labels = [1, 3, 2, 4] if connect == "4" else [1, 2, 3]
    palette = np.random.default_rng(42).integers(
        48, 256, (len(labels) + 1, 3), dtype=np.uint8
    )
    rendered = np.zeros((*a.shape, 3), np.uint8)
    for row, points, label in zip(r["components"], expected, labels):
        x, y = map(np.array, zip(*points))
        assert row == dict(
            label=label,
            pixels=len(points),
            bbox_xywh=[x.min(), y.min(), np.ptp(x) + 1, np.ptp(y) + 1],
            centroid_xy=[x.mean(), y.mean()],
            color_bgr=palette[label].tolist(),
        )
        rendered[y, x] = palette[label]
    np.testing.assert_array_equal(out, rendered)


@pytest.mark.parametrize("value", [0, 255])
def test_empty_or_all_foreground(value):
    out, r = measure(np.full((3, 4), value, np.uint8))
    assert r["foreground_pixels"] == r["retained_pixels"] == (12 if value else 0)
    assert r["retained_count"] == len(r["components"]) == (1 if value else 0)
    assert bool(out.any()) == bool(value)
    if value:
        assert r["components"][0]["centroid_xy"] == [1.5, 1]


def test_detail_cutoff_includes_late_larger_region_and_earliest_ties():
    a = np.zeros((5, 121), np.uint8)
    a[0, ::2] = 255  # 61 singleton labels then a two-pixel region
    a[3, :2] = 255
    out, r = measure(a)
    assert r["retained_pixels"] == r["foreground_pixels"] == 63
    assert r["retained_count"] == 62 and r["detail_limit"] == 50 and r["truncated"]
    assert [row["label"] for row in r["components"]] == [62, *range(1, 50)]
    np.testing.assert_array_equal(out.any(axis=2), a != 0)
