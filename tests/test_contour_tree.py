import numpy as np
import pytest

from engine import run


def inspect(mask, level=127, polarity="亮前景"):
    report = {}
    out = run(mask, "contour_tree", dict(level=level, polarity=polarity), report=report)
    return out, report


def test_nested_rectangles_pixel_center_areas_and_parent_ids():
    a = np.zeros((27, 27), np.uint8)
    a[3:24, 3:24] = 255
    a[7:20, 7:20] = 0
    a[11:16, 11:16] = 140
    out, r = inspect(a)
    assert (
        r["outermost_count"],
        r["foreground_components"],
        r["holes"],
        r["euler"],
    ) == (1, 2, 1, 1)
    assert r["max_depth"] == 2 and r["contour_count"] == 3
    rows = sorted(r["records"], key=lambda row: row["depth"])
    assert [row["parent"] for row in rows] == [None, rows[0]["id"], rows[1]["id"]]
    # 13x13 black square's hole outline passes through adjacent foreground
    # pixel centers: 14x14 square minus four half-unit corners.
    assert [row["contour_area_px2"] for row in rows] == [400, 194, 16]
    assert tuple(out[3, 3]) == tuple(out[11, 11]) == (215, 208, 42)
    assert tuple(out[6, 8]) == (30, 135, 255)
    assert inspect(a, 140)[1]["euler"] == 0  # threshold equality is background
    assert inspect(255 - a, 127, "暗前景")[1]["records"] == r["records"]


def test_four_connected_background_and_eight_connected_foreground():
    # Corner touches the center diagonally, not 4-connected: center is a hole.
    a = np.full((3, 3), 255, np.uint8)
    a[0, 0] = a[1, 1] = 0
    assert inspect(a)[1]["holes"] == 1
    a[0, 1] = 0
    assert inspect(a)[1]["holes"] == 0
    a = np.eye(5, dtype=np.uint8) * 255
    r = inspect(a)[1]
    assert (
        r["foreground_components"],
        r["holes"],
        r["records"][0]["contour_area_px2"],
    ) == (1, 0, 0)


def test_empty_full_bounded_report_cap():
    for value, count in ((0, 0), (255, 1)):
        r = inspect(np.full((5, 6), value, np.uint8))[1]
        assert (r["contour_count"], r["holes"], r["euler"]) == (count, 0, count)
        assert r["max_depth"] == (0 if count else None)
    a = np.zeros((25, 25), np.uint8)
    a[::3, ::3] = 255
    r = inspect(a)[1]
    assert r["truncated"] and r["foreground_components"] == r["euler"] == 81
    assert len(r["records"]) == r["detail_limit"] == 64
    with pytest.raises(ValueError, match="100 万"):
        inspect(np.zeros((1001, 1000), np.uint8))


def test_all_three_by_three_grids_against_independent_region_flood():
    def component_count(cells, diagonal):
        count = 0
        while cells:
            stack = [cells.pop()]
            count += 1
            while stack:
                x, y = stack.pop()
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)] + (
                    [(1, 1), (1, -1), (-1, 1), (-1, -1)] if diagonal else []
                ):
                    q = x + dx, y + dy
                    if q in cells:
                        cells.remove(q)
                        stack.append(q)
        return count

    universe = {(x, y) for y in range(-1, 4) for x in range(-1, 4)}
    for bits in range(512):
        a = np.zeros((3, 3), np.uint8)
        fg = {(x, y) for y in range(3) for x in range(3) if bits & (1 << (3 * y + x))}
        for x, y in fg:
            a[y, x] = 255
        r = inspect(a)[1]
        expected_holes = component_count(universe - fg, False) - 1  # padded exterior
        expected_fg = component_count(fg, True)
        assert (r["foreground_components"], r["holes"], r["euler"]) == (
            expected_fg,
            expected_holes,
            expected_fg - expected_holes,
        ), bits
