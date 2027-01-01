"""Verify connected-component controls and standalone replay with a known mask."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=components")
    expect(page.locator("#metricTitle")).to_have_text("连通域测量 · 8 连通")
    source = np.zeros((32, 32), np.uint8)
    source[1:3, 2:4] = 255
    source[3, 4] = 255  # diagonal neighbor
    source[10, 10:12] = 255
    cv2.imwrite(str(folder / "source.png"), source)
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#metricNote")).to_have_text("没有符合最小面积的前景区域。")
    page.locator("#field-area").fill("2")
    expect(page.locator("#metricGrid")).to_contain_text("7 / 7")
    page.locator("#field-connect").select_option("4")
    expect(page.locator("#metricTitle")).to_have_text("连通域测量 · 4 连通")
    expect(page.locator("#metricGrid")).to_contain_text("6 / 7")
    expect(page.locator("#metricGrid")).to_contain_text("2.50, 1.50")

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
    assert [r["retained_count"], r["retained_pixels"], r["foreground_pixels"]] == [
        2,
        6,
        7,
    ]
    palette = np.random.default_rng(42).integers(48, 256, (4, 3), dtype=np.uint8)
    expected = np.zeros((*source.shape, 3), np.uint8)
    expected[1:3, 2:4] = palette[1]
    expected[10, 10:12] = palette[3]
    np.testing.assert_array_equal(cv2.imread(str(folder / "preview.png")), expected)
    assert [
        (v["label"], v["bbox_xywh"], v["centroid_xy"]) for v in r["components"]
    ] == [(1, [2, 1, 2, 2], [2.5, 1.5]), (3, [10, 10, 2, 1], [10.5, 10])]
    assert not errors, errors
    print(
        "Chromium: upload, area filter, 4/8 diagonal switch, independent exact colors/geometry, standalone byte-identical PNG and equal report JSON."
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
