"""Verify live thinning controls and standalone PNG/JSON replay."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=guo_hall")
    expect(page.locator("#metricTitle")).to_contain_text("拓扑细化")
    # Dark compact rectangle touches two image borders; equality is dark foreground.
    source = np.full((14, 19), 200, np.uint8)
    source[:5, :5] = 110
    cv2.imwrite(str(folder / "source.png"), source)
    page.locator("#file").set_input_files(folder / "source.png")
    page.locator("#field-polarity").select_option("暗前景")
    page.locator("#field-limit").fill("1")
    expect(page.locator("#metricNote")).to_contain_text("达到所选轮数")
    page.locator("#field-level").fill("109")
    expect(page.locator("#metricNote")).to_contain_text("整轮无删除")
    page.locator("#field-level").fill("110")
    expect(page.locator("#metricNote")).to_contain_text("达到所选轮数")
    page.locator("#field-limit").fill("6")
    expect(page.locator("#metricTitle")).to_have_text("拓扑细化 · 已收敛")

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
    assert (
        r["input_pixels"],
        r["retained_pixels"],
        r["iterations"],
        r["effective_limit"],
        r["stop_reason"],
    ) == (25, 1, 3, 6, "stable")
    expected = np.zeros_like(source)
    expected[2, 2] = 255
    assert np.array_equal(cv2.imread(str(folder / "preview.png"), 0), expected)
    assert not errors, errors
    print(
        "Chromium: Guo–Hall iteration limit, threshold and polarity controls; isolated replay PNG bytes and JSON match."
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
