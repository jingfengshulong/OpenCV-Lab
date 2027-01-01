"""Template scoring on an explicit grid of top-lefts, independent of the matcher."""

import json

import cv2
import numpy as np
import pytest

from standard_ops import external_match, template


def ncc(a, patch):
    # Deliberately naive reference on tiny fixtures; no OpenCV matcher or peak finder.
    h, w = patch.shape
    centered = patch - patch.mean()
    grid = []
    for row in range(a.shape[0] - h + 1):
        values = []
        for col in range(a.shape[1] - w + 1):
            window = a[row : row + h, col : col + w].astype(float)
            window -= window.mean()
            denom = np.linalg.norm(centered) * np.linalg.norm(window)
            values.append(np.sum(centered * window) / denom if denom else 0)
        grid.append(values)
    return np.array(grid)


@pytest.mark.parametrize("repeat", [True, False])
@pytest.mark.parametrize("corner", [True, False])
def test_same_geometry_scope_and_nonoverlap_pixels(repeat, corner):
    a = np.random.default_rng(93).integers(0, 256, (20, 25), np.uint8)
    x, y, w, h = (20, 16, 5, 4) if corner else (5, 4, 5, 4)
    patch = a[y : y + h, x : x + w]
    if repeat:
        a[:h, :w] = patch
    args = (x * 4, y * 5, w * 4, h * 5)
    raw = cv2.matchTemplate(a, patch, cv2.TM_CCOEFF_NORMED)
    corr = ncc(a, patch)
    np.testing.assert_allclose(raw, corr, atol=1e-5)
    heat, rh = template(a, "相关热图", *args)
    expected_heat = cv2.applyColorMap(
        np.rint((raw + 1) * 127.5).clip(0, 255).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    np.testing.assert_array_equal(heat, expected_heat)
    assert (
        rh["candidate_count"] == raw.size and rh["search_scope"] == "including_source"
    )
    assert rh["source_xy"] == [x, y] and rh["best_score"] == pytest.approx(1, abs=1e-5)
    u, v = rh["best_xy"]
    assert corr[v, u] == pytest.approx(1)
    output, r = template(a, "查找重复", *args)
    # Rectangle intersection, evaluated separately on every candidate.
    valid = [
        (u, v)
        for v, u in np.ndindex(raw.shape)
        if u + w <= x or u >= x + w or v + h <= y or v >= y + h
    ]
    u, v = max(valid, key=lambda pos: corr[pos[1], pos[0]])
    assert r["best_xy"] == [u, v] and (not repeat or (u, v) == (0, 0))
    assert r["best_score"] == pytest.approx(corr[v, u], abs=1e-5)
    assert r["search_scope"] == "nonoverlap" and r["candidate_count"] == len(valid)
    assert r["template_size"] == [w, h] and r["score_map_size"] == [21, 17]
    assert len(json.dumps(r)) < 500
    expected = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(expected, (x, y), (x + w - 1, y + h - 1), (235, 232, 0), 2)
    cv2.rectangle(expected, (u, v), (u + w - 1, v + h - 1), (22, 20, 255), 2)
    cv2.putText(
        expected,
        f"{raw[v, u]:.3f}",
        (u, max(16, v - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (22, 20, 255),
        2,
    )
    np.testing.assert_array_equal(output, expected)


def test_no_nonoverlap_has_no_fake_peak_but_heatmap_still_valid():
    a = np.arange(36, dtype=np.uint8).reshape(6, 6)
    heat, report = template(a, "相关热图", 0, 0, 100, 100)
    assert heat.shape == (1, 1, 3) and report["best_xy"] == [0, 0]
    assert report["candidate_count"] == 1
    with pytest.raises(ValueError, match="没有非重叠候选"):
        template(a, "查找重复", 0, 0, 100, 100)
    for view in ("相关热图", "查找重复"):
        with pytest.raises(ValueError, match="纯色"):
            template(np.zeros_like(a), view, 0, 0, 100, 100)


@pytest.mark.parametrize("threshold,passed", [(0.1, True), (1, False)])
@pytest.mark.parametrize("view", ["相关热图", "最佳位置"])
def test_external_threshold_changes_box_not_peak_or_map(threshold, passed, view):
    rng = np.random.default_rng(49)
    a = rng.integers(0, 256, (42, 51), np.uint8)
    patch = a[29:36, 31:40].copy()
    patch[0, 0] ^= 127  # correlation <1; known unique peak
    raw = cv2.matchTemplate(a, patch, cv2.TM_CCOEFF_NORMED)
    out, r = external_match(a, "template.png", view, threshold, template_image=patch)
    assert r["best_xy"] == [31, 29] and r["best_score"] == pytest.approx(
        ncc(a, patch).max(), abs=1e-5
    )
    assert r["threshold_passed"] is passed and r["search_scope"] == "external"
    assert r["template_size"] == [9, 7] and r["score_map_size"] == [43, 36]
    assert r["candidate_count"] == 43 * 36
    if view == "相关热图":
        expected = cv2.applyColorMap(
            np.rint((raw + 1) * 127.5).clip(0, 255).astype(np.uint8), cv2.COLORMAP_TURBO
        )
    else:
        expected = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        if passed:
            cv2.rectangle(expected, (31, 29), (39, 35), (36, 27, 255), 2)
        for color, thick in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(
                expected,
                f"{raw[29, 31]:.3f} (31,29)",
                (4, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                thick,
                cv2.LINE_AA,
            )
    np.testing.assert_array_equal(out, expected)


def test_negative_one_is_a_real_match_not_an_excluded_peak():
    patch = np.uint8([[0, 255], [255, 0]])
    a = np.hstack([patch, 255 - patch])
    _, r = template(a, "查找重复", 0, 0, 50, 100)
    assert r["candidate_count"] == 1 and r["best_xy"] == [2, 0]
    assert r["best_score"] == -1
    _, external = external_match(
        255 - patch, "template.png", "最佳位置", -1, template_image=patch
    )
    assert external["best_score"] == -1 and external["threshold_passed"] is True


@pytest.mark.parametrize(
    "method", ["TM_CCOEFF_NORMED", "TM_CCORR_NORMED", "TM_SQDIFF_NORMED"]
)
@pytest.mark.parametrize("scene", ["textured", "gain", "offset", "zero", "inverse"])
def test_external_methods_native_grid(method, scene):
    rng = np.random.default_rng(81)
    patch = rng.integers(10, 100, (7, 9), np.uint8)
    image = rng.integers(0, 255, (32, 41), np.uint8)
    if scene == "zero":
        image.fill(0)  # all candidates tie: OpenCV's first top-left wins
    elif scene == "inverse":
        image = 255 - patch  # only candidate, even for a very poor score
    else:
        image[19:26, 27:36] = {
            "gain": 2 * patch,
            "offset": patch + 80,
            "textured": patch,
        }[scene]
    raw = cv2.matchTemplate(image, patch, getattr(cv2, method))
    distance = method == "TM_SQDIFF_NORMED"
    i = np.argmin(raw) if distance else np.argmax(raw)
    y, x = np.unravel_index(i, raw.shape)
    best = 1 - float(raw[y, x]) if distance else float(raw[y, x])
    heat, r = external_match(
        image, "template.png", "相关热图", best, method, template_image=patch
    )
    assert r["best_xy"] == [x, y] and r["method"] == method
    assert r["raw_score"] == raw[y, x] and r["best_score"] == best
    assert r["score_transform"] == ("1 - raw" if distance else "raw")
    assert r["threshold_passed"] is True
    if scene == "zero":
        assert r["best_xy"] == [0, 0] and best == 0
    if scene == "inverse" and method == "TM_CCOEFF_NORMED":
        assert best == pytest.approx(-1, abs=1e-5)
    if scene in ("gain", "offset") and method == "TM_CCOEFF_NORMED":
        assert best == pytest.approx(1, abs=1e-5)
    value = (
        (1 - raw) * 255
        if distance
        else (raw * 255 if method == "TM_CCORR_NORMED" else (raw + 1) * 127.5)
    )
    np.testing.assert_array_equal(
        heat,
        cv2.applyColorMap(
            np.rint(value).clip(0, 255).astype("uint8"), cv2.COLORMAP_TURBO
        ),
    )
    if best < 1:
        again, below = external_match(
            image,
            "template.png",
            "相关热图",
            np.nextafter(best, 1.0),
            method,
            template_image=patch,
        )
        assert not below["threshold_passed"]
        np.testing.assert_array_equal(heat, again)
    with pytest.raises(ValueError, match="纯色"):
        external_match(
            image,
            "template.png",
            "最佳位置",
            0,
            method,
            template_image=np.zeros_like(patch),
        )


def test_external_old_schema_only_migration():
    from engine import validate

    old = {"ref": "template.png", "view": "相关热图", "minimum": 0.75}
    assert validate("external_match", old) == {**old, "method": "TM_CCOEFF_NORMED"}
    for invalid in (
        {"ref": "template.png"},
        {**old, "extra": 1},
        {**old, "method": "TM_SQDIFF"},
    ):
        with pytest.raises(ValueError):
            validate("external_match", invalid)
