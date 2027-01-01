"""Check aligned Lab distance controls and offline PNG/JSON parity in Chromium."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=deltae76")
    expect(page.locator("#metricTitle")).to_have_text("双图色差 · CIE76")
    expect(page.locator("#templateName")).to_contain_text("色卡右半侧红蓝交换")
    a = np.zeros((36, 60), np.uint8)
    b = np.zeros((36, 60, 3), np.uint8)
    b[:, 40:] = 255
    cv2.imwrite(str(folder / "source.png"), a)
    cv2.imwrite(str(folder / "reference.png"), b)
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#notice")).to_contain_text("两图尺寸不同")
    page.locator("#templateFile").set_input_files(folder / "reference.png")
    expect(page.locator("#metricGrid")).to_contain_text("720 / 2160")
    page.locator("#field-display_max").fill("200")
    expect(page.locator("#metricNote")).to_contain_text("ΔE ≥ 200")
    page.locator("#field-threshold").fill("100")
    expect(page.locator("#metricGrid")).to_contain_text("超过 100 ΔE")
    expect(page.locator("#metricGrid")).to_contain_text("0 / 2160")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "map.png")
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
            "--template",
            "reference.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=40,
    )
    np.testing.assert_array_equal(
        cv2.imread(str(folder / "map.png"), cv2.IMREAD_UNCHANGED),
        np.where(b[:, :, 0] == 255, 128, 0),
    )
    assert (folder / "map.png").read_bytes() == (folder / "offline.png").read_bytes()
    r = json.loads((folder / "web.json").read_text())
    assert r == json.loads((folder / "offline.json").read_text())
    assert (
        abs(r["1"]["mean_delta_e"] - 100 / 3) < 1e-4
        and r["1"]["above_count"] == 0
        and r["1"]["p95_delta_e"] == 100
    )
    assert not errors, errors
    print(
        "Chromium: paired recolored demo, mismatched/recovered uploads, fixed grayscale display and strict threshold counts, independent black/white values, standalone PNG/JSON parity."
    )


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
