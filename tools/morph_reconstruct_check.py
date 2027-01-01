"""Real Chromium: reconstruction limits, convergence and isolated replay."""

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
    page.goto(
        os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=morph_reconstruct"
    )
    expect(page.locator("#metricTitle")).to_have_text("形态学重建 · 开重建")
    a = np.full((80, 120), 100, np.uint8)
    a[5:30, 5:30] = 220
    a[15, 30:100] = 220
    a[20, 110] = 220
    a[45:70, 5:30] = 20
    a[55, 30:100] = 20
    a[60, 110] = 20
    cv2.imwrite(str(folder / "input.png"), a)
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#metricGrid")).to_contain_text("已收敛")
    page.locator("#field-limit").fill("1")
    expect(page.locator("#metricGrid")).to_contain_text("未确认收敛")
    page.locator("#field-limit").fill("256")
    expect(page.locator("#metricGrid")).to_contain_text("已收敛")
    page.locator("#field-mode").select_option("闭重建")
    expect(page.locator("#metricTitle")).to_have_text("形态学重建 · 闭重建")
    page.locator("#field-connect").select_option("4 邻域")
    expect(page.locator("#metricGrid")).to_contain_text("已收敛")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    saved = cv2.imread(str(folder / "web.png"), -1)
    assert saved[55, 95] == 20 and saved[60, 110] == 100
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
    assert live["1"]["params"] == dict(mode="闭重建", k=9, connect="4 邻域", limit=256)
    assert live["1"]["converged"] and live["1"]["last_changed_pixels"] == 0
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
