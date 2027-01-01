"""Real Chromium: zero-crossing controls and independent exact PNG/JSON."""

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
    a = np.full((64, 80), 20, np.uint8)
    a[:, 40:] = 220
    cv2.imwrite(str(folder / "input.png"), a)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=zero_crossing")
    expect(page.locator("#metricTitle")).to_have_text("LoG · 带符号拉普拉斯")
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#metricGrid div").first).to_contain_text("64")
    page.locator("#field-threshold").fill("1020")
    expect(page.locator("#metricGrid div").first).to_contain_text("0")
    page.locator("#field-threshold").fill("8")
    page.locator("#field-sigma").fill("1.5")
    page.locator("#field-neighbors").select_option("含对角线")
    expect(page.locator("#metricGrid div").first).to_contain_text("64")

    def save(button, filename):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / filename)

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
    assert live["1"]["edge_pixels"] == 64 and live["1"]["params"] == dict(
        sigma=1.5, threshold=8, neighbors="含对角线"
    )
    assert not errors, errors


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(16000)
        verify(page, Path(temp))
        browser.close()
