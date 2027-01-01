"""Real Chromium: DCT retention controls and standalone reproducibility."""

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
    expect.set_options(timeout=20000)
    # Each horizontal row alternates black and 254; no vertical variation.
    a = np.tile(np.array([0, 254] * 8 + [0], np.uint8), (11, 1))
    cv2.imwrite(str(folder / "input.png"), a)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=dct_restore")
    expect(page.locator("#metricTitle")).to_have_text("分块 DCT 重建 · 8×8")
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#metricGrid")).to_contain_text("24 × 16")
    page.locator("#field-keep_x").fill("1")
    page.locator("#field-keep_y").fill("1")
    expect(page.locator("#metricGrid")).to_contain_text("6 / 384")
    canvas = page.locator("#dctEnergyGrid")
    expect(canvas).to_have_attribute(
        "aria-label", "DCT 能量矩阵，横轴 u、纵轴 v，保留 1×1 个频率位置"
    )
    first_image = canvas.evaluate("el => el.toDataURL()")

    page.locator("#field-keep_x").fill("8")
    expect(page.locator("#metricGrid")).to_contain_text("48 / 384")
    expect(page.locator("#metricGrid")).to_contain_text("0.00 / ∞")
    expect(canvas).to_have_attribute(
        "aria-label", "DCT 能量矩阵，横轴 u、纵轴 v，保留 8×1 个频率位置"
    )
    assert first_image != canvas.evaluate("el => el.toDataURL()")

    page.locator("#field-keep_x").fill("2")
    expect(page.locator("#metricGrid")).to_contain_text("12 / 384")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    save("#saveReport", "web.json")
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
    assert (folder / "offline.png").read_bytes() == (folder / "web.png").read_bytes()
    live = json.loads((folder / "web.json").read_text())
    assert live == json.loads((folder / "offline.json").read_text())
    assert live["1"]["params"] == dict(keep_x=2, keep_y=1)
    assert 0 < live["1"]["retained_energy_fraction"] < 1
    energy = np.asarray(live["1"]["coefficient_energy_fraction_yx"])
    np.testing.assert_allclose(energy[1:, :], 0, atol=1e-12)
    assert abs(energy.sum() - 1) < 1e-9
    assert abs(energy[:1, :2].sum() - live["1"]["retained_energy_fraction"]) < 1e-9
    cv2.imwrite(str(folder / "zero.png"), np.zeros((11, 17), np.uint8))
    page.locator("#file").set_input_files(folder / "zero.png")
    expect(page.locator("#name")).to_have_text("zero.png")
    expect(canvas).to_have_attribute(
        "aria-label", "DCT 能量矩阵，横轴 u、纵轴 v，保留 2×1 个频率位置；无能量"
    )
    expect(page.locator("#metricGrid")).to_contain_text("无能量")
    assert not errors, errors


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(16000)
        verify(page, Path(tmp))
        browser.close()
