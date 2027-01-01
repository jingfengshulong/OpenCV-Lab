"""Chromium: native model controls, exact identity and exported replay."""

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
    expect.set_options(timeout=20000)
    a = np.zeros((71, 101, 3), np.uint8)
    for x in range(5, 101, 10):
        cv2.line(a, (x, 0), (x, 70), (90, 180, 250), 2)
    for y in range(5, 71, 10):
        cv2.line(a, (0, y), (100, y), (250, 180, 90), 2)
    cv2.imwrite(str(folder / "input.png"), a)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=lens_correct")
    expect(page.locator("#metricTitle")).to_have_text("镜头校正 · 假定内参")
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#metricGrid")).to_contain_text("50.00, 35.00")
    for k in ("k1", "k2", "p1", "p2"):
        page.locator("#field-" + k).fill("0")
    expect(page.locator("#metricGrid")).to_contain_text("0 / 0 / 0 / 0")
    expect(page.locator("#metricGrid")).to_contain_text("100.0%")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "identity.png")
    np.testing.assert_array_equal(cv2.imread(str(folder / "identity.png")), a)
    page.locator("#field-focal").fill("0.75")
    page.locator("#field-k1").fill("0.3")
    page.locator("#field-k2").fill("0.15")
    page.locator("#field-p1").fill("-0.02")
    page.locator("#field-p2").fill("0.015")
    page.locator("#field-edge").select_option("复制")
    expect(page.locator("#metricGrid")).to_contain_text("75.75")
    expect(page.locator("#metricGrid")).to_contain_text("0.3 / 0.15 / -0.02 / 0.015")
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
    assert live["1"]["params"] == dict(
        focal=0.75, k1=0.3, k2=0.15, p1=-0.02, p2=0.015, edge="复制"
    )
    assert 0 < live["1"]["sample_center_fraction"] < 1
    assert not errors, errors


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(20000)
        verify(page, Path(tmp))
        browser.close()
