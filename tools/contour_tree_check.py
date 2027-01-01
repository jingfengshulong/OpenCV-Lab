"""Verify contour controls and standalone replay against known raster and geometry."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=contour_tree")
    expect(page.locator("#metricTitle")).to_have_text("孔洞与嵌套轮廓 · 轮廓树")
    source = np.zeros((96, 96), np.uint8)
    source[10:86, 10:86] = 255
    source[20:76, 20:76] = 0
    source[40:56, 40:56] = 140
    cv2.imwrite(str(folder / "source.png"), source)
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#metricNote")).to_contain_text("3 / 3")
    page.locator("#field-level").fill("140")
    expect(page.locator("#metricNote")).to_contain_text("2 / 2")
    page.locator("#field-polarity").select_option("暗前景")
    expect(page.locator("#metricNote")).to_contain_text("3 / 3")
    page.locator("#field-level").fill("127")
    expect(page.locator("#metricNote")).to_contain_text("4 / 4")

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
    assert (r["foreground_components"], r["holes"], r["euler"], r["max_depth"]) == (
        2,
        2,
        0,
        3,
    )
    assert sorted(row["depth"] for row in r["records"]) == [0, 1, 2, 3]
    pixels = cv2.imread(str(folder / "preview.png"))
    assert tuple(pixels[0, 0]) == (215, 208, 42)
    assert tuple(pixels[9, 15]) == (30, 135, 255)
    assert not errors, errors
    print(
        "Chromium: nesting, threshold and polarity controls; isolated replay PNG bytes and JSON match."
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
        if target := os.getenv("LAB_CHECK_DIR"):
            shutil.copytree(temp, target)
