"""Real Chromium: native detail enhancement, controls, recovery and exports."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(page, folder):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    y, x = np.indices((73, 107))
    base = np.where(x < 53, 70, 145)
    a = np.uint8(np.stack((base + (x + y) % 3 * 5, base + y % 20, base + 30), axis=-1))
    cv2.imwrite(str(folder / "input.png"), a)
    cv2.imwrite(str(folder / "tiny.png"), a[:2])
    mono = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(folder / "mono.png"), mono)
    page.goto(os.environ["LAB_URL"] + "/?demo=detail_enhance")
    title, grid = page.locator("#metricTitle"), page.locator("#metricGrid")
    expect(title).to_have_text("保边细节 · 原生增强")
    page.locator("#file").set_input_files(folder / "tiny.png")
    expect(page.locator("#notice")).to_contain_text("短边至少 3 px")
    page.locator("#file").set_input_files(folder / "mono.png")
    expect(page.locator("#name")).to_have_text("mono.png")
    expect(grid).to_contain_text("1 / 3")
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(grid).to_contain_text("3 / 3")
    page.locator("#field-sigma").fill("42")
    page.locator("#field-range_sigma").fill("0.35")
    expected = cv2.detailEnhance(a, sigma_s=42, sigma_r=0.35)
    delta = cv2.absdiff(a, expected)
    expect(grid).to_contain_text(str(np.count_nonzero(np.any(delta > 0, axis=2))))
    expect(grid).to_contain_text(f"{delta.mean():.2f} / {delta.max()}")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    save("#saveReport", "web.json")
    np.testing.assert_array_equal(cv2.imread(str(folder / "web.png"), -1), expected)
    live = json.loads((folder / "web.json").read_text())
    assert live["1"]["params"] == dict(sigma=42, range_sigma=0.35)
    page.locator("#python").click()
    save("#savePy", "full.py")
    page.locator("#close").click()
    page.locator("#exportStep").click()
    expect(page.locator("#stepPython")).to_be_visible()
    save("#stepInputPng", "step-input.png")
    save("#stepPython", "step.py")
    page.locator("#exitStepExport").click()
    for prefix, source in (("full", "input.png"), ("step", "step-input.png")):
        subprocess.run(
            [
                sys.executable,
                "-I",
                prefix + ".py",
                source,
                prefix + ".png",
                "--report",
                prefix + ".json",
            ],
            cwd=folder,
            check=True,
            timeout=30,
        )
        assert (folder / (prefix + ".png")).read_bytes() == (
            folder / "web.png"
        ).read_bytes()
        assert json.loads((folder / (prefix + ".json")).read_text()) == live
    page.locator("#search").fill("detail Enhance")
    page.locator("#galleryOpen").click()
    expect(page.locator("#galleryGrid article")).to_have_count(1)
    expect(page.locator("#galleryGrid img.galleryOutput")).to_be_visible()
    page.locator("#galleryExit").click()
    assert not errors, errors
    print(
        "detailEnhance: native parity, grayscale BGR, tiny recovery, report, exports, gallery OK"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ["CHROMIUM_PATH"])
        page = browser.new_page()
        page.set_default_timeout(20000)
        expect.set_options(timeout=20000)
        verify(page, Path(tmp))
        browser.close()
