"""Live controls, measured output, recipe and standalone guided-filter reproducibility."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=guided_smooth")
    expect(page.locator("#title")).to_have_text("灰度引导滤波")
    a = np.random.default_rng(4).integers(0, 256, (103, 81, 3), np.uint8)
    a[:, 40:] //= 3
    (folder / "input.png").write_bytes(cv2.imencode(".png", a)[1].tobytes())
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#steps small").first).to_contain_text("81×103")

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

    updated("#field-radius", "fill", "0")
    np.testing.assert_array_equal(cv2.imread(str(save("#download", "identity.png"))), a)
    updated("#field-radius", "fill", "4")
    updated("#field-epsilon", "fill", "0.08")
    updated("#field-border", "select_option", "复制")
    expect(page.locator("#metricGrid")).to_contain_text("BORDER_REPLICATE")
    expect(page.locator("#metricGrid")).to_contain_text("9 × 9")
    save("#download", "preview.png")
    recipe = json.loads(save("#save", "recipe.json").read_text())["steps"][0]
    params = {"radius": 4, "epsilon": 0.08, "border": "复制"}
    assert recipe["op"] == "guided_smooth" and recipe["params"] == params
    live = json.loads(save("#saveReport", "live.json").read_text())
    assert live["1"]["params"] == params and live["1"]["window"] == [9, 9]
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
        "Chromium: identity, radius, normalized epsilon and border changed; PNG and report reproduced exactly by downloaded CLI."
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
