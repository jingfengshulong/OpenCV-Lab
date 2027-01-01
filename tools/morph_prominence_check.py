"""Real Chromium H-dome / H-basin parameters, reports and both Python exports."""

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
    a = np.tile(np.uint8([0, 20, 200, 100, 110, 110, 100, 0]), (32, 1))
    cv2.imwrite(str(folder / "input.png"), 255 - a)
    page.goto(os.environ["LAB_URL"] + "/?demo=morph_prominence")
    title, grid = page.locator("#metricTitle"), page.locator("#metricGrid")
    expect(title).to_have_text("形态学峰谷 · 亮峰 H-dome")
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    page.locator("#field-mode").select_option("暗谷 H-basin")
    expect(title).to_have_text("形态学峰谷 · 暗谷 H-basin")
    page.locator("#field-height").fill("40")
    page.locator("#field-connect").select_option("4 邻域")
    page.locator("#field-limit").fill("1")
    expect(grid).to_contain_text("未确认收敛")
    expect(page.locator("#metricNote")).to_contain_text("上界")
    page.locator("#field-limit").fill("256")
    expect(grid).to_contain_text("已收敛")
    expect(grid).to_contain_text("96 / 32")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    save("#saveReport", "web.json")
    expected = np.tile(np.uint8([0, 0, 40, 0, 10, 10, 0, 0]), (32, 1))
    np.testing.assert_array_equal(cv2.imread(str(folder / "web.png"), 0), expected)
    live = json.loads((folder / "web.json").read_text())
    assert live["1"]["converged"] and live["1"]["full_height_pixels"] == 32
    assert live["1"]["params"] == dict(
        mode="暗谷 H-basin", height=40, connect="4 邻域", limit=256
    )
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
    page.locator("#search").fill("H-dome H-basin")
    page.locator("#galleryOpen").click()
    expect(page.locator("#galleryGrid article")).to_have_count(1)
    expect(page.locator("#galleryGrid img.galleryOutput")).to_be_visible()
    page.locator("#galleryExit").click()
    assert not errors, errors
    print(
        "H-dome/H-basin: known residual, limit warning, full/step PNG & JSON, gallery OK"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ["CHROMIUM_PATH"])
        page = browser.new_page()
        page.set_default_timeout(20000)
        expect.set_options(timeout=20000)
        verify(page, Path(tmp))
        browser.close()
