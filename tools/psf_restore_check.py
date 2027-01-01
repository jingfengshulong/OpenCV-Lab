"""Run live deblurring with a synthetic circular degradation and downloaded script."""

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
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=psf_restore")
    expect(page.locator("#title")).to_have_text("已知核正则去模糊")
    expect(page.locator("#name")).to_contain_text("水平五点")
    y, x = np.indices((67, 91))
    plane = (80 + 65 * ((x // 7 + y // 11) % 2)).astype(np.uint8)
    clean = np.stack(
        [plane, np.roll(plane, 3, axis=0), np.roll(plane, 2, axis=1)], axis=2
    )
    degraded = np.rint(
        sum(np.roll(clean.astype(float), j, axis=1) for j in range(-2, 3)) / 5
    ).astype(np.uint8)
    cv2.imwrite(str(folder / "source.png"), degraded)
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#steps small").first).to_contain_text("91×67")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        p = folder / name
        event.value.save_as(p)
        return p

    def change(control, action, val):
        old = page.locator("#after").get_attribute("src")
        getattr(page.locator(control), action)(val)
        page.wait_for_function(
            "old => document.querySelector('#after').src !== old && !document.querySelector('#download').disabled",
            arg=old,
        )

    change("#field-size", "fill", "1")
    np.testing.assert_array_equal(
        cv2.imread(str(save("#download", "same.png"))), degraded
    )
    change("#field-size", "fill", "5")
    change("#field-k", "fill", "0.005")
    restored = cv2.imread(str(save("#download", "horizontal.png")))

    def mse(a):
        return np.mean((a.astype(float) - clean) ** 2)

    assert mse(restored) < mse(degraded) * 0.3
    change("#field-angle", "fill", "90")
    assert mse(cv2.imread(str(save("#download", "wrong.png")))) > mse(restored)
    change("#field-mode", "select_option", "散焦圆盘")
    expect(page.locator("#field-angle")).to_be_disabled()
    save("#download", "disk.png")
    recipe = json.loads(save("#save", "recipe.json").read_text())["steps"][0]
    assert recipe["params"] == dict(size=5, angle=90, k=0.005, mode="散焦圆盘")
    page.locator("#python").click()
    save("#savePy", "lab.py")
    subprocess.run(
        [sys.executable, "-I", "lab.py", "source.png", "offline.png"],
        cwd=folder,
        timeout=30,
        check=True,
    )
    assert (folder / "offline.png").read_bytes() == (folder / "disk.png").read_bytes()
    assert not errors, errors
    print(
        "Chromium: known horizontal circular blur improved; wrong direction worse; identity, regularization, disk, recipe and byte-identical standalone PNG verified."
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
