"""Verify rotated-crop controls and standalone PNG/JSON replay."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=rotated_crop")
    expect(page.locator("#metricTitle")).to_contain_text("前景旋转框")
    source = np.full((31, 47, 3), 255, np.uint8)
    source[5:14, 4:21] = np.random.default_rng(4).integers(
        40, 100, size=(9, 17, 3), dtype=np.uint8
    )
    source[19:21, 28:31] = 50
    cv2.imwrite(str(folder / "source.png"), source)
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#inMeta")).to_contain_text("47 × 31")
    page.locator("#field-polarity").select_option("暗前景")
    expect(page.locator("#metricGrid")).to_contain_text("47×31 → 17×9")
    page.locator("#field-scope").select_option("全部前景")
    expect(page.locator("#metricGrid")).to_contain_text("2 / 159")
    page.locator("#field-level").fill("0")
    expect(page.locator("#notice")).to_contain_text("没有前景")
    expect(page.locator("#download")).to_be_disabled()
    page.locator("#field-level").fill("100")
    page.locator("#field-interpolation").select_option("最近邻")
    page.locator("#field-scope").select_option("最大连通块")
    expect(page.locator("#metricGrid")).to_contain_text("2 / 153")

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
    assert r["params"]["level"] == 100 and r["params"]["interpolation"] == "最近邻"
    assert r["components"] == 2 and r["selected_pixels"] == 153
    assert np.array_equal(cv2.imread(str(folder / "preview.png")), source[5:14, 4:21])
    assert not errors, errors
    print(
        "Chromium: rotated crop selection, polarity, interpolation and threshold error recovery; isolated replay PNG bytes and JSON match."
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
