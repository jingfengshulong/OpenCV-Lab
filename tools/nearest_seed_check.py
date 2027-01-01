"""Real Chromium: mask polarity and actual nearest known pixel propagation."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=nearest_seed")
    expect(page.locator("#metricTitle")).to_have_text("最近像素传播 · 参考掩码")
    # Two distinct colored seed columns, separated by unknown pixels.
    a = np.full((40, 80, 3), 40, np.uint8)
    a[:, 10] = (20, 100, 230)
    a[:, 60] = (190, 60, 15)
    ref = np.zeros((40, 80), np.uint8)
    ref[:, 10] = ref[:, 60] = 200
    cv2.imwrite(str(folder / "source.png"), a)
    cv2.imwrite(str(folder / "ref.png"), ref)
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    page.locator("#templateFile").set_input_files(folder / "ref.png")
    expect(page.locator("#templateName")).to_contain_text("ref.png")
    expect(page.locator("#metricGrid")).to_contain_text("80 · 2.5%")
    page.locator("#field-ref_level").fill("255")
    expect(page.locator("#notice")).to_contain_text("没有已知种子")
    page.locator("#field-ref_level").fill("127")
    page.locator("#field-ref_side").select_option("暗前景")
    expect(page.locator("#metricGrid")).to_contain_text("3120 · 97.5%")
    page.locator("#field-ref_side").select_option("亮前景")
    expect(page.locator("#metricGrid")).to_contain_text("80 · 2.5%")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    saved = cv2.imread(str(folder / "web.png"))
    assert np.all(saved[:, 0] == a[:, 10]) and np.all(saved[:, -1] == a[:, 60])
    save("#saveReport", "web.json")
    page.locator("#python").click()
    save("#savePy", "offline.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "offline.py",
            "source.png",
            "offline.png",
            "--template",
            "ref.png",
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
    assert live["1"]["known_pixels"] == 80 and live["1"]["propagated_pixels"] == 3120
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
