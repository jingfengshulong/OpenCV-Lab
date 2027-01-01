"""Real native-grid endpoint picking and CSV replay against OpenCV pixel truth."""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify_csv(path, img, source, step, start, end):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dx, dy = end[0] - start[0], end[1] - start[1]
    n = max(abs(dx), abs(dy))
    assert len(rows) == n + 1
    for i, row in enumerate(rows):
        # Integer floor division, including negative deltas and half-pixel ties.
        x, y = (
            v + (2 * i * d + n) // (2 * n) if n else v for v, d in zip(start, (dx, dy))
        )
        b, g, r = img[y, x]
        assert row.pop("image") == source and row.pop("step") == step
        distance = float(row.pop("distance_px"))
        assert math.isclose(distance, math.hypot(dx, dy) * i / max(n, 1), abs_tol=1e-12)
        assert {k: int(v) for k, v in row.items()} == dict(
            width=img.shape[1],
            height=img.shape[0],
            index=i,
            x=x,
            y=y,
            gray=gray[y, x],
            b=b,
            g=g,
            r=r,
        )
    print(path.name, source, len(rows), "samples verified", start, end)


def run(page, folder):
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request", lambda req: requests.append(req.url) if "/api/" in req.url else None
    )
    loc = page.locator

    def download(button, name):
        with page.expect_download() as dl:
            loc("#" + button).click()
        path = folder / name
        dl.value.save_as(path)
        return path

    def inspect():
        expect(loc("#compare")).to_be_enabled()
        loc("#compare").click()
        loc("#profileDetails summary").click()
        loc("#profileAxis").select_option("segment")
        expect(loc("#segmentNote")).to_be_visible()
        expect(loc("#split")).to_be_hidden()
        empty()

    def empty():
        expect(loc("#saveProfile")).to_be_disabled()
        assert loc("#segmentControls input").evaluate_all(
            "fields=>fields.every(f=>f.value==='')"
        )

    def pick(img, p):
        h, w = img.shape[:2]
        loc("#wipe").scroll_into_view_if_needed()
        box = loc("#wipe").bounding_box()
        assert abs(box["width"] / box["height"] - w / h) < 0.001
        page.mouse.click(
            box["x"] + (p[0] + 0.5) * box["width"] / w,
            box["y"] + (p[1] + 0.5) * box["height"] / h,
        )

    def check(name, img, source, step, a, b):
        pick(img, a)
        expect(loc("#saveProfile")).to_be_disabled()
        pick(img, b)
        expect(loc("#saveProfile")).to_be_enabled()
        assert loc("#segmentControls input").evaluate_all(
            "fields=>fields.map(f=>f.valueAsNumber)"
        ) == [*a, *b]
        verify_csv(download("saveProfile", name + ".csv"), img, source, step, a, b)

    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    expect(loc("#compare")).to_be_enabled()
    y, x = np.indices((72, 120))
    image = np.uint8(np.stack([x + 2 * y, 3 * y, 255 * (x >= 60)], axis=2))
    crop = image[:, 30:90]
    result = 255 - crop
    cv2.imwrite(str(folder / "source.png"), image)
    loc("#file").set_input_files(folder / "source.png")
    expect(loc("#name")).to_have_text("source.png")
    recipe = dict(
        version=1,
        steps=[
            dict(op="crop", enabled=True, params=dict(x=25, y=0, width=50, height=100)),
            dict(op="invert", enabled=True, params={}),
        ],
    )
    loc("#json").set_input_files(
        dict(
            name="stages.json",
            mimeType="application/json",
            buffer=json.dumps(recipe).encode(),
        )
    )
    expect(loc("#steps button")).to_have_count(2)
    expect(loc("#compare")).to_be_enabled()
    png = download("download", "before.png").read_bytes()
    assert np.array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), 1), result)
    count = len(requests)
    inspect()
    report = download("saveInspect", "before.json").read_bytes()
    check("result", result, "result", "2", (59, 0), (0, 71))
    plots = set()
    for plane in ["gray", "0", "1", "2"]:
        loc("#plane").select_option(plane)
        plots.add(loc("#profilePlot").evaluate("c=>c.toDataURL()"))
    assert len(plots) == 4
    assert download("saveInspect", "after.json").read_bytes() == report
    loc("#profileGrid").select_option("before")
    empty()
    check("original", image, "original", "", (0, 0), (119, 71))
    check("point", image, "original", "", (112, 47), (112, 47))
    expect(loc("#profileInfo")).to_contain_text("0 px · 1 点")
    assert len(requests) == count
    loc("#inspectBase").select_option("step_input")
    expect(loc("#segmentNote")).to_contain_text("第 2 步输入")
    empty()
    assert len(requests) == count + 1 and requests[-1].endswith("/api/render")
    check("step", crop, "step_input", "2", (3, 13), (55, 39))
    page.set_viewport_size({"width": 390, "height": 844})
    assert loc("#inspector").evaluate("el=>el.scrollWidth<=el.clientWidth+1")
    assert (
        download("saveProfile", "narrow.csv").read_bytes()
        == (folder / "step.csv").read_bytes()
    )
    check("mobile", crop, "step_input", "2", (0, 71), (59, 0))
    loc("#segmentControls input").nth(2).fill("60")
    expect(loc("#saveProfile")).to_be_disabled()
    loc("#segmentControls input").nth(2).fill("2")
    verify_csv(
        download("saveProfile", "edited.csv"), crop, "step_input", "2", (0, 71), (2, 0)
    )
    loc("#clearSegment").click()
    empty()
    loc("#profileAxis").select_option("row")
    expect(loc("#split")).to_be_visible()
    loc("#exitInspect").click()
    page.set_viewport_size({"width": 1400, "height": 1020})
    assert download("download", "after.png").read_bytes() == png
    assert json.loads(download("save", "recipe.json").read_text()) == recipe
    loc("#python").click()
    download("savePy", "lab.py")
    loc("#close").click()
    assert len(requests) == count + 1
    subprocess.run(
        [sys.executable, "-I", "lab.py", "source.png", "offline.png"],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "offline.png").read_bytes() == png
    # A failed prefix request must not leave a CSV for an obsolete grid, or
    # hide the fallback warning behind the segment-specific instructions.
    inspect()
    loc("#profileGrid").select_option("before")
    pick(image, (10, 20))
    pick(image, (80, 40))
    expect(loc("#saveProfile")).to_be_enabled()
    page.route(
        "**/api/render",
        lambda route: route.fulfill(status=404, json={"error": "模拟读取失败"}),
        times=1,
    )
    loc("#inspectBase").select_option("step_input")
    expect(loc("#segmentNote")).to_contain_text("已恢复原图")
    expect(loc("#inspectBase")).to_have_value("original")
    empty()
    loc("#inspectBase").select_option("step_input")
    expect(loc("#segmentNote")).to_contain_text("第 2 步输入")
    expect(loc("#segmentNote")).not_to_contain_text("已恢复原图")
    empty()
    loc("#exitInspect").click()
    loc("#steps button").first.click()
    loc("#intermediate").click()
    inspect()
    check("intermediate", crop, "result", "1", (59, 21), (0, 0))
    loc("#exitInspect").click()
    loc("#field-width").fill("25")
    inspect()
    check("changed", image[:, 30:60], "result", "1", (3, 1), (8, 70))
    loc("#exitInspect").click()
    # A new downscaled source replaces both grids. Numeric entry reaches every
    # native column, including pixels that share a CSS pixel with their neighbours.
    ramp = np.arange(4096, dtype=np.uint16)
    wide = np.tile(
        np.stack((ramp % 256, ramp // 16, 255 - ramp % 256), axis=1).astype(np.uint8),
        (128, 1, 1),
    )
    cv2.imwrite(str(folder / "wide.png"), wide)
    loc("#file").set_input_files(folder / "wide.png")
    expect(loc("#name")).to_have_text("wide.png")
    expect(loc("#compare")).to_be_enabled()
    count = len(requests)
    inspect()
    loc("#profileGrid").select_option("before")
    empty()
    assert loc("#wipe").bounding_box()["width"] < wide.shape[1]
    fields = loc("#segmentControls input")
    for i, v in enumerate([0, 127, 4094, 0]):
        fields.nth(i).fill(str(v))
    fields.nth(2).press("ArrowUp")
    verify_csv(
        download("saveProfile", "wide.csv"), wide, "original", "", (0, 127), (4095, 0)
    )
    loc("#profileDetails summary").click()
    expect(loc("#split")).to_be_visible()
    loc("#profileDetails summary").click()
    expect(loc("#segmentNote")).to_be_visible()
    empty()
    loc("#exitInspect").click()
    assert len(requests) == count
    assert not errors, errors
    print(
        "Verified changed intermediate, native grids, channel plots, JSON, PNG and standalone replay. No extra renders for measurement. Explicit step input requests, fallback and retry verified."
    )


if __name__ == "__main__":
    expect.set_options(timeout=12000)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        )
        run(browser.new_page(viewport={"width": 1400, "height": 1020}), Path(tmp))
        browser.close()
        if target := os.getenv("LAB_CHECK_DIR"):
            shutil.copytree(tmp, target)
