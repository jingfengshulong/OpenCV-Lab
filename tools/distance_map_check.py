"""Verify live threshold and metric changes, raw distances and offline replay."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=distance_map")
    expect(page.locator("#metricTitle")).to_have_text("距离变换 · L2 · 5×5 近似")
    source = np.full((64, 96), 200, np.uint8)
    source[:, 40:] = 150
    source[0, 0] = 0
    cv2.imwrite(str(folder / "source.png"), source)
    page.locator("#file").set_input_files(folder / "source.png")
    grid = page.locator("#metricGrid")
    expect(grid).to_contain_text("6143 / 1")
    page.locator("#field-level").fill("255")
    expect(page.locator("#metricNote")).to_contain_text("没有前景")
    page.locator("#field-level").fill("180")
    expect(grid).to_contain_text("2559 / 3585")
    page.locator("#field-metric").select_option("L2 精确")
    expect(page.locator("#metricTitle")).to_have_text("距离变换 · L2 精确")
    expect(grid).to_contain_text("40.000")
    expect(grid).to_contain_text("0, 40")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    save("#saveReport", "web.json")
    page.locator("#python").click()
    save("#savePy", "export.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "export.py",
            "source.png",
            "offline.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "web.png").read_bytes() == (folder / "offline.png").read_bytes()
    reports = json.loads((folder / "web.json").read_text())
    offline = json.loads((folder / "offline.json").read_text())
    assert reports == offline, (reports, offline)
    r = reports["1"]
    y, x = np.indices(source.shape)
    exact = np.minimum(np.hypot(x, y), np.maximum(40 - x, 0))
    assert r["peak_xy"] == [0, 40] and r["max_distance_px"] == 40
    assert abs(r["mean_distance_px"] - exact.sum() / 2559) < 1e-5
    assert not errors, errors
    print(
        "Chromium: threshold and metric controls, no-foreground state, known Euclidean distances, byte-identical offline PNG and equal JSON."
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
