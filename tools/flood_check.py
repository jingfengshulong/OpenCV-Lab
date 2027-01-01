"""Real Chromium: legacy flood recipe and native range/connectivity controls."""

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
    gradient = np.tile(np.arange(8, dtype=np.uint8) * 8, (4, 1))
    base = np.uint8([12, 34, 56])
    color = np.full((3, 3, 3), 255, np.uint8)
    color[np.eye(3, dtype=bool)] = base
    cv2.imwrite(str(folder / "gradient.png"), gradient)
    cv2.imwrite(str(folder / "color.png"), color)
    old = {
        "version": 1,
        "steps": [dict(op="flood", enabled=True, params=dict(x=0, y=0, diff=8))],
    }
    (folder / "legacy.json").write_text(json.dumps(old), encoding="utf-8")
    page.goto(os.environ["LAB_URL"] + "/?demo=flood")
    title, grid = page.locator("#metricTitle"), page.locator("#metricGrid")
    expect(title).to_have_text("种子漫水填充 · 固定范围")
    page.locator("#file").set_input_files(folder / "gradient.png")
    expect(page.locator("#name")).to_have_text("gradient.png")
    page.locator("#json").set_input_files(folder / "legacy.json")
    expect(page.locator("#field-diff")).to_have_value("8")
    expect(page.locator("#field-connect")).to_have_value("4")
    expect(page.locator("#field-range_mode")).to_have_value("固定范围")
    expect(grid).to_contain_text("8 · 25.0%")
    page.locator("#field-range_mode").select_option("浮动范围")
    expect(title).to_have_text("种子漫水填充 · 浮动范围")
    expect(grid).to_contain_text("32 · 100.0%")
    expect(page.locator("#metricNote")).to_contain_text("沿渐变扩散")
    page.locator("#file").set_input_files(folder / "color.png")
    expect(page.locator("#name")).to_have_text("color.png")
    page.locator("#field-range_mode").select_option("固定范围")
    page.locator("#field-diff").fill("0")
    expect(grid).to_contain_text("1 ·")
    page.locator("#field-connect").select_option("8")
    expect(grid).to_contain_text("3 ·")
    expect(grid).to_contain_text("12 / 34 / 56")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    save("#saveReport", "web.json")
    np.testing.assert_array_equal(
        cv2.imread(str(folder / "web.png"), 0), np.eye(3, dtype=np.uint8) * 255
    )
    live = json.loads((folder / "web.json").read_text())
    assert live["1"]["seed_values"] == [12, 34, 56]
    assert live["1"]["filled_pixels"] == 3 and live["1"]["bbox_xywh"] == [0, 0, 3, 3]
    assert live["1"]["params"] == dict(
        x=0, y=0, diff=0, connect="8", range_mode="固定范围"
    )
    page.locator("#python").click()
    save("#savePy", "full.py")
    page.locator("#close").click()
    page.locator("#exportStep").click()
    expect(page.locator("#stepPython")).to_be_visible()
    save("#stepInputPng", "step-input.png")
    save("#stepPython", "step.py")
    page.locator("#exitStepExport").click()
    for prefix, source in (("full", "color.png"), ("step", "step-input.png")):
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
    page.locator("#search").fill("种子漫水填充")
    page.locator("#galleryOpen").click()
    expect(page.locator("#galleryGrid article")).to_have_count(1)
    expect(page.locator("#galleryGrid img.galleryOutput")).to_be_visible()
    page.locator("#galleryExit").click()
    assert not errors, errors
    print(
        "floodFill: legacy recipe, fixed/floating gradient, four/eight diagonal, BGR seed, exact full/step PNG/JSON, gallery OK"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ["CHROMIUM_PATH"])
        page = browser.new_page()
        page.set_default_timeout(20000)
        expect.set_options(timeout=20000)
        verify(page, Path(tmp))
        browser.close()
