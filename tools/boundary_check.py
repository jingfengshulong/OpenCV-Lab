"""Check pixel boundary distance controls and offline PNG/JSON parity in Chromium."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=mask_boundary")
    expect(page.locator("#metricTitle")).to_have_text("掩码边界距离 · 像素中心")
    a = np.zeros((36, 60), np.uint8)
    b = np.full((36, 60, 3), 255, np.uint8)
    a[10, 20] = 150
    b[13, 24] = 100
    cv2.imwrite(str(folder / "source.png"), a)
    cv2.imwrite(str(folder / "reference.png"), b)
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#notice")).to_contain_text("两图尺寸不同")
    page.locator("#templateFile").set_input_files(folder / "reference.png")
    page.locator("#field-ref_side").select_option("暗前景")
    page.locator("#field-ref_level").fill("100")
    page.locator("#field-level").fill("150")
    expect(page.locator("#metricGrid")).to_contain_text("未定义")
    page.locator("#field-level").fill("149")
    page.locator("#field-tolerance").fill("5")
    expect(page.locator("#metricGrid")).to_contain_text("5 px")
    expect(page.locator("#metricGrid")).to_contain_text("100.0%")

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
    expected = np.full((36, 60, 3), (44, 40, 36), np.uint8)
    expected[10, 20] = (32, 140, 255)
    expected[13, 24] = (235, 143, 49)
    np.testing.assert_array_equal(cv2.imread(str(folder / "map.png")), expected)
    assert (folder / "map.png").read_bytes() == (folder / "offline.png").read_bytes()
    r = json.loads((folder / "web.json").read_text())
    assert r == json.loads((folder / "offline.json").read_text())
    row = r["1"]
    assert row["hausdorff_px"] == row["hd95_px"] == row["symmetric_mean_px"] == 5
    assert (
        row["pred_edge_px"]
        == row["ref_edge_px"]
        == row["pred_within"]
        == row["ref_within"]
        == 1
    )
    assert not errors, errors
    print(
        "Chromium: paired mask demo, mismatched/recovered uploads, empty/threshold/polarity controls, exact 3-4-5 boundary distance, standalone PNG/JSON parity."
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
