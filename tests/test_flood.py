import base64
import json
import subprocess
import sys
from collections import deque

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app
from engine import run, validate
from runtime import png

client = TestClient(app.app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


def measure(a, **changes):
    params = dict(x=0, y=0, diff=8, connect="4", range_mode="固定范围") | changes
    r = {}
    before = a.copy()
    result = run(a, "flood", params, report=r)
    np.testing.assert_array_equal(a, before)
    assert result.shape == a.shape[:2] and result.dtype == np.uint8
    json.dumps(r, allow_nan=False)
    return result, r


def independent(a, seed, diff, connect, mode):
    """Reachable set in the graph of candidate pixels, no OpenCV morphology."""
    h, w = a.shape[:2]
    plane = a.astype(np.int16)
    sx, sy = seed
    work = deque([(sx, sy)])
    visited = {(sx, sy)}
    offsets = [(0, 1), (0, -1), (-1, 0), (1, 0)]
    if connect == "8":
        offsets += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    while work:
        x, y = work.popleft()
        reference = plane[sy, sx] if mode == "固定范围" else plane[y, x]
        for dx, dy in offsets:
            u, v = x + dx, y + dy
            if (
                0 <= u < w
                and 0 <= v < h
                and (u, v) not in visited
                and np.all(np.abs(plane[v, u] - reference) <= diff)
            ):
                visited.add((u, v))
                work.append((u, v))
    out = np.zeros((h, w), np.uint8)
    for x, y in visited:
        out[y, x] = 255
    return out


@pytest.mark.parametrize("mode", ["固定范围", "浮动范围"])
@pytest.mark.parametrize("connect", ["4", "8"])
@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("size", [(1, 1), (1, 7), (7, 1), (7, 9)])
def test_native_and_independent_fill(mode, connect, color, size):
    h, w = size
    y, x = np.indices(size)
    gray = np.uint8(2 * x + 5 * y)
    a = np.stack((gray, gray * 2, 255 - gray), axis=-1) if color else gray
    params = dict(x=50, y=100, diff=8, connect=connect, range_mode=mode)
    out, r = measure(a, **params)
    seed = (round((w - 1) * 0.5), h - 1)
    flags = int(connect) | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    if mode == "固定范围":
        flags |= cv2.FLOODFILL_FIXED_RANGE
    native_count, _, mask, native_rect = cv2.floodFill(
        a.copy(), np.zeros((h + 2, w + 2), np.uint8), seed, 0, (8,) * 3, (8,) * 3, flags
    )
    expected = independent(a, seed, 8, connect, mode)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(out, mask[1:-1, 1:-1])
    assert r["filled_pixels"] == native_count == np.count_nonzero(expected)
    assert r["filled_fraction"] == native_count / (h * w)
    assert r["bbox_xywh"] == list(native_rect)
    assert r["seed_xy"] == list(seed) and r["input_wh"] == [w, h]
    assert r["seed_values"] == np.asarray(a[seed[1], seed[0]]).reshape(-1).tolist()
    assert r["seed_channels"] == ("BGR" if color else "gray")
    assert r["connectivity"] == int(connect) and r["range_mode"] == mode


def test_gradient_diagonal_and_channel_threshold():
    gradient = np.uint8([[0, 8, 16, 24, 32]])
    fixed, _ = measure(gradient)
    floating, _ = measure(gradient, range_mode="浮动范围")
    np.testing.assert_array_equal(fixed, [[255, 255, 0, 0, 0]])
    np.testing.assert_array_equal(floating, [[255, 255, 255, 255, 255]])
    diagonal = np.where(np.eye(3), 0, 255).astype(np.uint8)
    four, _ = measure(diagonal, diff=0)
    eight, _ = measure(diagonal, diff=0, connect="8")
    assert np.count_nonzero(four) == 1 and np.count_nonzero(eight) == 3
    color = np.uint8([[[10, 10, 10], [18, 10, 10], [10, 19, 10]]])
    out, _ = measure(color)
    np.testing.assert_array_equal(out, [[255, 255, 0]])


def test_full_range_and_legacy_schema_validation():
    a = np.uint8([[0, 100, 255], [255, 20, 10]])
    out, r = measure(a, x=100, y=100, diff=255)
    assert np.all(out == 255)
    assert r["seed_xy"] == [2, 1] and r["bbox_xywh"] == [0, 0, 3, 2]
    old = dict(x=23, y=75, diff=4)
    assert validate("flood", old) == old | dict(connect="4", range_mode="固定范围")
    for p in (
        old | {"connect": "4"},
        old | {"range_mode": "固定范围"},
        old | {"unknown": 0},
    ):
        with pytest.raises(ValueError):
            validate("flood", p)
    for edits in (
        dict(diff=-1),
        dict(x=101),
        dict(connect="6"),
        dict(range_mode="未知"),
    ):
        with pytest.raises(ValueError):
            measure(a, **edits)
    with pytest.raises(ValueError, match="4096"):
        measure(np.broadcast_to(np.uint8(0), (1, 4097)))


@pytest.mark.parametrize("color", [False, True])
def test_old_recipe_api_and_standalone_match_exact_old_output(tmp_path, color):
    y, x = np.indices((29, 41))
    g = np.uint8((x * 3 + y * 8) % 256)
    a = np.stack((g, g // 2, 255 - g), axis=-1) if color else g
    params = dict(x=31, y=69, diff=21)
    seed = (round(40 * 0.31), round(28 * 0.69))
    # Exact old call (original 4-neighbor fixed range, symmetric diff).
    _, _, mask, _ = cv2.floodFill(
        a.copy(),
        np.zeros((31, 43), np.uint8),
        seed,
        0,
        (21,) * 3,
        (21,) * 3,
        4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8),
    )
    expected = mask[1:-1, 1:-1].copy()
    recipe = {"version": 1, "steps": [dict(op="flood", enabled=True, params=params)]}
    imported = client.post("/api/recipe", json=recipe)
    assert imported.status_code == 200
    assert imported.json()["steps"][0]["params"] == params | dict(
        connect="4", range_mode="固定范围"
    )
    token = client.post("/api/upload", content=png(a)).json()["token"]
    result = client.post("/api/render", json=dict(recipe=recipe, token=token, focus=0))
    assert result.status_code == 200, result.text[:200]
    data = result.json()
    assert data["warning"] is None and data["code"] == data["stepCode"]
    assert base64.b64decode(data["image"]["url"].split(",")[1]) == png(expected)
    (tmp_path / "input.png").write_bytes(png(a))
    (tmp_path / "flood.py").write_text(data["code"], encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "flood.py",
            "input.png",
            "output.png",
            "--report",
            "report.json",
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    assert (tmp_path / "output.png").read_bytes() == png(expected)
    assert json.loads((tmp_path / "report.json").read_text()) == {
        "1": data["details"][0]["report"]
    }
