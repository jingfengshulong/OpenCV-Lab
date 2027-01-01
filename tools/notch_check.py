"""Exercise demo, live frequency controls, and exact PNG / report replay in Chromium."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=notch_reject")
    expect(page.locator("#name")).to_contain_text("周期条纹标板")
    expect(page.locator("#metricGrid")).to_contain_text("24, 0")
    expect(page.locator("#metricNote")).to_contain_text("320 × 224")

    def get(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    get("#source", "input.png")
    page.locator("#field-strength").fill("0")
    expect(page.locator("#metricGrid").get_by_text("0%", exact=True)).to_be_visible()
    get("#download", "unchanged.png")
    assert (folder / "unchanged.png").read_bytes() == (
        folder / "input.png"
    ).read_bytes()
    page.locator("#field-kx").fill("25")
    page.locator("#field-ky").fill("-1")
    page.locator("#field-radius").fill("2")
    page.locator("#field-strength").fill("75")
    expect(page.locator("#metricGrid")).to_contain_text("25, -1")
    expect(page.locator("#metricGrid").get_by_text("75%", exact=True)).to_be_visible()
    get("#download", "visible.png")
    get("#saveReport", "web.json")
    page.locator("#python").click()
    get("#savePy", "lab.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "lab.py",
            "input.png",
            "replayed.png",
            "--report",
            "replayed.json",
        ],
        cwd=folder,
        check=True,
        timeout=60,
    )
    assert (folder / "visible.png").read_bytes() == (
        folder / "replayed.png"
    ).read_bytes()
    d = json.loads((folder / "web.json").read_text())
    assert d == json.loads((folder / "replayed.json").read_text())
    assert d["1"]["selected_bins"] == 26
    before, after = (
        cv2.imread(str(folder / f), 0) for f in ("input.png", "visible.png")
    )
    # k=(24,0) lies inside the selected disk; keep about 1/4 of its amplitude.
    ratio = abs(np.fft.rfft2(after)[0, 24] / np.fft.rfft2(before)[0, 24])
    assert abs(ratio - 0.25) < 0.01
    assert not errors, errors
    print(
        f"Chromium notch: demo, all controls, zero-strength identity, PNG+JSON exact; amplitude ratio {ratio:.4f}."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(10000)
        verify(page, Path(temp))
        browser.close()
