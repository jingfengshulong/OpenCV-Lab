"""Validate the actual browser controls, impulse footprint, PSF report and standalone CLI."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=psf_blur")
    expect(page.locator("#title")).to_have_text("运动与散焦模糊")
    expect(page.locator("#field-angle")).to_be_enabled()
    a = np.zeros((60, 81, 3), np.uint8)
    a[30, 40] = [65, 130, 195]
    (folder / "input.png").write_bytes(cv2.imencode(".png", a)[1].tobytes())
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#steps small").first).to_contain_text("81×60")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        path = folder / name
        event.value.save_as(path)
        return path

    def updated(control, action, value):
        old = page.locator("#after").get_attribute("src")
        getattr(page.locator(control), action)(value)
        page.wait_for_function(
            "old => document.querySelector('#after').src !== old && !document.querySelector('#download').disabled",
            arg=old,
        )

    updated("#field-size", "fill", "1")
    np.testing.assert_array_equal(cv2.imread(str(save("#download", "one.png"))), a)
    updated("#field-size", "fill", "5")
    updated("#field-angle", "fill", "90")
    oracle = np.zeros_like(a)
    oracle[28:33, 40] = [13, 26, 39]
    np.testing.assert_array_equal(
        cv2.imread(str(save("#download", "line.png"))), oracle
    )
    updated("#field-mode", "select_option", "散焦圆盘")
    expect(page.locator("#field-angle")).to_be_disabled()
    oracle[:] = 0
    ys, xs = np.ogrid[:60, :81]
    oracle[(ys - 30) ** 2 + (xs - 40) ** 2 <= 4] = [5, 10, 15]
    np.testing.assert_array_equal(
        cv2.imread(str(save("#download", "selected.png"))), oracle
    )
    page.locator("#metricNote summary").click()
    expect(page.locator("#metricNote pre")).to_have_text(
        "··■··\n·■■■·\n■■■■■\n·■■■·\n··■··"
    )
    report = json.loads(save("#saveReport", "viewed.json").read_text())["1"]
    assert report["support_pixels"] == 13
    recipe = json.loads(save("#save", "recipe.json").read_text())["steps"][0]
    assert recipe["op"] == "psf_blur" and recipe["params"] == {
        "mode": "散焦圆盘",
        "angle": 90,
        "size": 5,
    }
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
    assert (folder / "offline.png").read_bytes() == (
        folder / "selected.png"
    ).read_bytes()
    assert json.loads((folder / "offline.json").read_text())["1"] == report
    assert not errors, errors
    print(
        "Chromium: identity, vertical line and exact 13-site disk PSF; displayed kernel and report, exported recipe, standalone JSON/PNG matched."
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
