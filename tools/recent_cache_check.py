"""Actual browser reuse, selected-step input and independent replay."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    expect(page.locator("#download")).to_be_enabled()
    y, x = np.indices((60, 96))
    a = np.uint8(np.stack([5 * x % 256, 3 * y, x + y], axis=2))
    cv2.imwrite(str(folder / "source.png"), a)
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    steps = [
        dict(op="dct_restore", enabled=True, params=dict(keep_x=3, keep_y=3)),
        dict(op="resize", enabled=True, params=dict(percent=75, interp="区域")),
        dict(
            op="local_normalize", enabled=True, params=dict(k=5, sigma_floor=5, gain=32)
        ),
    ]
    with page.expect_response("**/api/recipe"):
        page.locator("#json").set_input_files(
            dict(
                name="recipe.json",
                mimeType="application/json",
                buffer=json.dumps(dict(version=1, steps=steps)).encode(),
            )
        )
    expect(page.locator("#steps button")).to_have_count(3)
    expect(page.locator("#exportStep")).to_be_enabled()

    def wait_gain(response):
        if not response.url.endswith("/api/render"):
            return False
        recipe = response.request.post_data_json.get("recipe", {})
        current = recipe.get("steps", [])
        return len(current) == 3 and current[-1]["params"].get("gain") == 48

    with page.expect_response(wait_gain) as event:
        page.locator("#field-gain").fill("48")
    accepted = event.value.json()
    assert [bool(d.get("cached")) for d in accepted["details"]] == [True, True, False]
    assert accepted["details"][0]["report"]["coefficient_energy_fraction_yx"]
    expect(page.locator("#exportStep")).to_be_enabled()
    expect(page.locator("#steps button").nth(0)).to_contain_text("复用")
    expect(page.locator("#steps button").nth(1)).to_contain_text("复用")

    def save(button, name):
        with page.expect_download() as event:
            page.locator("#" + button).click()
        path = folder / name
        event.value.save_as(path)
        return path

    save("download", "web.png")
    save("saveReport", "web.json")
    page.locator("#exportStep").click()
    expect(page.locator("#stepInfo")).to_contain_text("第 2 步输出")
    save("stepInputPng", "input.png")
    save("stepPython", "lab.py")
    recipe = json.loads(save("stepRecipe", "step.json").read_text())
    expected = dict(steps[-1])
    expected["params"] = dict(expected["params"], gain=48)
    assert recipe == dict(version=1, steps=[expected])
    page.locator("#exitStepExport").click()
    subprocess.run(
        [
            sys.executable,
            "-I",
            "lab.py",
            "input.png",
            "result.png",
            "--report",
            "report.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "result.png").read_bytes() == (folder / "web.png").read_bytes()
    full = json.loads((folder / "web.json").read_text())
    assert json.loads((folder / "report.json").read_text()) == {"1": full["3"]}

    # The actual exported step input must equal the workbench's selected
    # 75%-resized prefix preview, not a final-image thumbnail.
    page.locator("#steps button").nth(1).click()
    expect(page.locator("#download")).to_be_enabled()
    page.locator("#intermediate").click()
    expect(page.locator("#download")).to_be_enabled()
    save("download", "prefix.png")
    assert (folder / "prefix.png").read_bytes() == (folder / "input.png").read_bytes()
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
