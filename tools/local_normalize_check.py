"""Real Chromium local contrast control, flat response, exact standalone replay."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def run(page, folder):
    expect.set_options(timeout=20000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=local_normalize")
    expect(page.locator("#metricTitle")).to_have_text("局部标准化 · 有符号灰度响应")
    flat = np.full((50, 80), 90, np.uint8)
    cv2.imwrite(str(folder / "flat.png"), flat)
    page.locator("#file").set_input_files(folder / "flat.png")
    expect(page.locator("#name")).to_have_text("flat.png")
    expect(page.locator("#metricGrid")).to_contain_text("4000 · 100.0%")
    expect(page.locator("#metricGrid")).to_contain_text("0.00 / 0.00")

    def save(button, filename):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / filename)

    save("#download", "flat-result.png")
    np.testing.assert_array_equal(
        cv2.imread(str(folder / "flat-result.png"), -1), np.full_like(flat, 128)
    )
    y, x = np.indices((60, 90))
    a = np.uint8(55 + (x // 2) + np.where((x % 10) < 4, 40, 0))
    cv2.imwrite(str(folder / "input.png"), a)
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    page.locator("#field-k").fill("5")
    page.locator("#field-sigma_floor").fill("64")
    expect(page.locator("#metricGrid")).to_contain_text("5400 · 100.0%")
    page.locator("#field-sigma_floor").fill("1")
    page.locator("#field-gain").fill("96")
    expect(page.locator("#metricGrid")).not_to_contain_text("5400 · 100.0%")
    save("#download", "web.png")
    save("#saveReport", "web.json")
    page.locator("#python").click()
    save("#savePy", "offline.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "offline.py",
            "input.png",
            "offline.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "offline.png").read_bytes() == (folder / "web.png").read_bytes()
    live = json.loads((folder / "web.json").read_text())
    assert live == json.loads((folder / "offline.json").read_text())
    assert live["1"]["params"] == dict(k=5, sigma_floor=1, gain=96)
    assert live["1"]["floored_pixels"] < 5400
    assert not errors, errors


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        )
        page = browser.new_page()
        page.set_default_timeout(20000)
        run(page, Path(tmp))
        browser.close()
