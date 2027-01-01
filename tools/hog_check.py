"""Real Chromium: native HOG gradient votes, controls, gallery and offline parity."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(page, folder):
    a = np.tile(np.arange(63, dtype=np.uint8), (35, 1)) * 4
    cv2.imwrite(str(folder / "input.png"), a)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(os.environ["LAB_URL"] + "/?demo=hog_cells")
    expect(page.locator("#metricTitle")).to_have_text("HOG 方向直方图 · 原生梯度投票")
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#metricGrid div").first).to_contain_text("4 × 3")
    page.locator("#field-cell").fill("8")
    page.locator("#field-bins").fill("6")
    expect(page.locator("#metricGrid div").first).to_contain_text("8 × 5")
    expect(page.locator("#metricGrid div").nth(2)).to_contain_text("240")
    expect(page.locator("#download")).to_be_enabled()

    def save(selector, filename):
        with page.expect_download() as event:
            page.locator(selector).click()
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
    assert live["1"]["raw_histogram_length"] == 240
    assert live["1"]["input_wh"] == [63, 35]
    page.locator("#close").click()
    page.locator("#search").fill("HOGDescriptor 梯度")
    page.locator("#galleryOpen").click()
    expect(page.locator("#galleryGrid article")).to_have_count(1)
    expect(page.locator("#galleryGrid img.galleryOutput")).to_be_visible()
    page.locator("#galleryExit").click()
    assert not errors, errors
    print(
        "Native HOG controls, 63x35 partial cells, gallery, byte-identical PNG/JSON OK"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ["CHROMIUM_PATH"], args=["--no-sandbox"]
        )
        verify(browser.new_page(), Path(tmp))
        browser.close()
