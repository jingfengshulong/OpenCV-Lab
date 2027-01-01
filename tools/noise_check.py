"""Live controls, downloaded PNGs/recipe and standalone seed reproducibility."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=seeded_noise")
    expect(page.locator("#title")).to_have_text("固定种子加噪")
    expect(page.locator("#field-percent")).to_be_disabled()
    a = np.full((60, 81, 3), 129, np.uint8)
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

    updated("#field-sigma", "fill", "0")
    np.testing.assert_array_equal(cv2.imread(str(save("#download", "zero.png"))), a)
    updated("#field-mode", "select_option", "椒盐")
    expect(page.locator("#field-sigma")).to_be_disabled()
    expect(page.locator("#field-percent")).to_be_enabled()
    updated("#field-percent", "fill", "25")
    updated("#field-seed", "fill", "2026")

    def preview(name):
        b = cv2.imread(str(save("#download", name)))
        assert np.all(b == b[:, :, 0:1])
        assert np.unique(b[:, :, 0], return_counts=True)[1].tolist() == [607, 3645, 608]
        return b

    b = preview("selected.png")
    updated("#field-seed", "fill", "2027")
    assert not np.array_equal(preview("different.png"), b)
    updated("#field-seed", "fill", "2026")
    np.testing.assert_array_equal(preview("repeat.png"), b)
    recipe = json.loads(save("#save", "recipe.json").read_text())["steps"][0]
    assert recipe["op"] == "seeded_noise" and recipe["params"] == {
        "mode": "椒盐",
        "percent": 25,
        "seed": 2026,
        "sigma": 0,
    }
    page.locator("#python").click()
    save("#savePy", "offline.py")
    subprocess.run(
        [sys.executable, "-I", "offline.py", "input.png", "offline.png"],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "offline.png").read_bytes() == (
        folder / "selected.png"
    ).read_bytes()
    assert not errors, errors
    print(
        "Chromium: zero Gaussian no-op; exact impulse counts and shared channels; new seed changes and restoring reproduces; actual recipe and standalone PNG byte-identical."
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
