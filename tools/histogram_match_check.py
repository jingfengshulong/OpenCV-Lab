"""Real browser histogram matching gallery, unequal images, live parameters, PNG/Python/JSON."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=histogram_match")
    expect(page.locator("#metricTitle")).to_contain_text("直方图匹配")
    expect(page.locator("#templateName")).to_contain_text("提亮")
    expect(page.locator("#metricNote")).to_contain_text("并列灰阶")

    def upload(id, name, a):
        page.locator(id).set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", a)[1].tobytes(),
            )
        )

    def get(id, name):
        with page.expect_download() as event:
            page.locator(id).click()
        event.value.save_as(folder / name)

    a = np.uint8([[225, 15], [15, 90]])
    b = np.uint8([[20, 80, 80, 80, 140, 140, 165, 165]])
    upload("#file", "四像素.png", a)
    expect(page.locator("#inMeta")).to_contain_text("2 × 2")
    upload("#templateFile", "八像素.png", b)
    expect(page.locator("#templateName")).to_contain_text("八像素.png")
    page.locator("#field-mode").select_option(label="灰度")
    page.locator("#field-strength").fill("50")
    expect(page.locator("#metricGrid")).to_contain_text("50%")
    expect(page.locator("#metricTitle")).to_contain_text("灰度")
    expect(page.locator("#notice")).to_be_hidden()
    for button, name in [
        ("#source", "a.png"),
        ("#saveTemplate", "b.png"),
        ("#download", "map.png"),
        ("#saveReport", "web.json"),
    ]:
        get(button, name)
    page.locator("#python").click()
    get("#savePy", "standalone.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "standalone.py",
            "a.png",
            "offline.png",
            "--template",
            "b.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=60,
    )
    assert (folder / "map.png").read_bytes() == (folder / "offline.png").read_bytes()
    report = json.loads((folder / "web.json").read_text())
    assert report == json.loads((folder / "offline.json").read_text())
    d = report["1"]
    expected = np.uint8([[195, 48], [48, 115]])
    assert np.array_equal(cv2.imread(str(folder / "map.png"), 0), expected)
    assert d["cdf_gap_before"] == 0.5 and d["cdf_gap_after"] == 0.375
    assert d["changed_luma_pixels"] == 4 and d["source_levels"] == 3
    assert not errors, errors
    print(
        "Chromium: reference gallery, mismatched uploads, mode and strength change, analytic half-strength output, exported PNG/JSON exact."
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
