"""Verify contour controls and standalone replay against known raster and geometry."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(page, folder):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=measure")
    expect(page.locator("#metricTitle")).to_have_text("轮廓几何测量 · 外轮廓")
    source = np.zeros((96, 160), np.uint8)
    source[10:31, 11:42] = 255
    source[14:20, 18:23] = 0
    cv2.fillPoly(source, [np.int32([[80, 50], [80, 62], [96, 50]])], 200)
    cv2.imwrite(str(folder / "source.png"), source)
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#metricGrid")).to_contain_text("2 / 2")
    page.locator("#field-area").fill("601")
    expect(page.locator("#metricNote")).to_have_text(
        "没有符合最小面积的非零面积外轮廓。"
    )
    page.locator("#field-shape").select_option("等效面积圆")
    page.locator("#field-area").fill("80")
    expect(page.locator("#metricGrid")).to_contain_text("600.0")
    expect(page.locator("#metricGrid")).to_contain_text("2 / 2")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "preview.png")
    save("#saveReport", "web.json")
    page.locator("#python").click()
    save("#savePy", "lab.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "lab.py",
            "source.png",
            "offline.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=35,
    )
    assert (folder / "preview.png").read_bytes() == (
        folder / "offline.png"
    ).read_bytes()
    reports = json.loads((folder / "web.json").read_text())
    assert reports == json.loads((folder / "offline.json").read_text())
    r = reports["1"]
    assert len(r["contours"]) == r["external_count"] == 2
    rect = r["contours"][0]
    assert rect["area_px2"] == 600 and rect["perimeter_px"] == 100
    assert rect["bbox_xywh"] == [11, 10, 31, 21]
    assert rect["centroid_xy"] == rect["enclosing_center_xy"] == [26, 20]
    # Captured from the original renderer before adding measurements.
    pixels = cv2.imread(str(folder / "preview.png"))
    assert (
        hashlib.sha256(pixels.tobytes()).hexdigest()
        == "c053c1046f5664d78d5bcf4918171468939aedff9b81294ba266c8ab48de3bf2"
    )
    assert not errors, errors
    print(
        "Chromium: upload, area filter, drawing mode, independently known geometry and legacy raster, standalone byte-identical PNG and equal report JSON."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(20000)
        verify(page, Path(temp))
        browser.close()
