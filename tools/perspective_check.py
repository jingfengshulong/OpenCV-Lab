"""Exercise the four-point picker, sizing and offline export through a live browser."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=perspective")
    expect(page.locator("#title")).to_have_text("四点透视")
    a = np.random.default_rng(9).integers(256, size=(101, 101, 3), dtype=np.uint8)
    (folder / "source.png").write_bytes(cv2.imencode(".png", a)[1].tobytes())
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    expect(page.locator("#steps small").first).to_contain_text("101×101")
    page.locator("#field-canvas").select_option(label="按边长估计")
    expect(page.locator("#field-out_w")).to_be_disabled()
    page.locator("#editGeo").click()
    inputs = page.locator("#geoNumbers input")
    for i, number in enumerate([10, 20, 70, 20, 70, 50, 10, 50]):
        inputs.nth(i).fill(str(number))
    expect(page.locator("#geoOutput")).to_contain_text("61 × 31")
    page.locator("#geoApply").click()
    expect(page.locator("#steps small").first).to_contain_text("61×31")

    def save(button, name):
        with page.expect_download() as d:
            page.locator(button).click()
        d.value.save_as(folder / name)

    save("#download", "auto.png")
    np.testing.assert_array_equal(cv2.imread(str(folder / "auto.png")), a[20:51, 10:71])
    page.locator("#field-canvas").select_option(label="指定尺寸")
    page.locator("#field-out_w").fill("4096")
    page.locator("#field-out_h").fill("1025")
    expect(page.locator("#notice")).to_contain_text("4,194,304")
    expect(page.locator("#download")).to_be_disabled()
    page.locator("#field-out_w").fill("31")
    page.locator("#field-out_h").fill("16")
    expect(page.locator("#steps small").first).to_contain_text("31×16")
    save("#download", "custom.png")
    np.testing.assert_array_equal(
        cv2.imread(str(folder / "custom.png")), a[20:51:2, 10:71:2]
    )
    save("#save", "recipe.json")
    params = json.loads((folder / "recipe.json").read_text())["steps"][0]["params"]
    assert (params["canvas"], params["out_w"], params["out_h"]) == ("指定尺寸", 31, 16)
    page.locator("#python").click()
    save("#savePy", "offline.py")
    subprocess.run(
        [sys.executable, "-I", "offline.py", "source.png", "offline.png"],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "offline.png").read_bytes() == (folder / "custom.png").read_bytes()
    assert not errors, errors
    print(
        "Chromium perspective: four-point picker, inclusive crop, bounded custom canvas, exact independent slices and byte-identical offline PNG."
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
