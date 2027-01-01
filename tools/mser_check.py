"""Live controls, measured output, recipe and standalone MSER reproducibility."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=mser_regions")
    expect(page.locator("#title")).to_have_text("MSER 稳定区域")
    a = np.full((80, 100, 3), 123, np.uint8)
    a[8:38, 20:50] = 10
    a[14:27, 26:39] = 70
    a[45:63, 56:84] = 230
    (folder / "input.png").write_bytes(cv2.imencode(".png", a)[1].tobytes())
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#steps small").first).to_contain_text("100×80")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        path = folder / name
        event.value.save_as(path)
        return path

    expect(page.locator("#metricGrid")).to_contain_text("4 / 4")
    page.locator("#field-show").fill("1")
    expect(page.locator("#metricGrid")).to_contain_text("4 / 1")
    page.locator("#field-min_area").fill("175")
    expect(page.locator("#metricGrid")).to_contain_text("3 / 1")
    page.locator("#field-max_area").fill("800")
    expect(page.locator("#metricGrid")).to_contain_text("2 / 1")
    save("#download", "preview.png")
    recipe = json.loads(save("#save", "recipe.json").read_text())["steps"][0]
    params = {
        "delta": 5,
        "min_area": 175,
        "max_area": 800,
        "max_variation": 0.25,
        "show": 1,
    }
    assert recipe["op"] == "mser_regions" and recipe["params"] == params
    live = json.loads(save("#saveReport", "live.json").read_text())
    assert live["1"]["params"] == params and live["1"]["regions"] == [
        {"bbox_xywh": [20, 8, 30, 30], "pixels": 731}
    ]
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
        folder / "preview.png"
    ).read_bytes()
    assert json.loads((folder / "offline.json").read_text()) == live
    assert not errors, errors
    print(
        "Chromium: native nested candidates, changed display and both area bounds; PNG and report reproduced exactly by downloaded CLI."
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
