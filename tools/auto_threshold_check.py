"""Verify live threshold and polarity on known data and independent offline replay."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=triangle")
    expect(page.locator("#metricTitle")).to_have_text("自动阈值 · Triangle")
    source = np.repeat(
        np.arange(10, 20, dtype=np.uint8), [200, 35, 20, 12, 9, 6, 4, 3, 2, 1]
    ).reshape(4, 73)
    source = np.repeat(source, 12, axis=0)
    cv2.imwrite(str(folder / "source.png"), source)
    page.locator("#file").set_input_files(folder / "source.png")
    grid = page.locator("#metricGrid")
    expect(grid).to_contain_text("灰度 > 12")
    expect(grid).to_contain_text("444 / 3504")
    page.locator("#field-invert").select_option("暗")
    expect(grid).to_contain_text("灰度 ≤ 12")
    expect(grid).to_contain_text("3060 / 3504")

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
    expected = source <= 12
    assert r["threshold"] == 12 and r["foreground_rule"] == "<="
    assert r["foreground_pixels"] == int(expected.sum()) == 3060
    assert r["foreground_fraction"] == expected.mean()
    np.testing.assert_array_equal(
        cv2.imread(str(folder / "offline.png"), 0), expected * 255
    )
    assert not errors, errors
    print(
        "Chromium: Triangle measured on skewed input, polarity changes, byte-identical PNG and equal offline JSON."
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
