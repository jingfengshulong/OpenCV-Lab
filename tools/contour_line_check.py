"""Chromium: a known diagonal, live polarity/sample controls, and isolated replay."""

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
    a = np.full((72, 90), 190, np.uint8)
    cv2.line(a, (10, 12), (60, 62), 22, 1)
    cv2.imwrite(str(folder / "input.png"), a)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=contour_line")
    expect(page.locator("#metricTitle")).to_have_text("最大前景块 · 轮廓直线拟合")
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    page.locator("#field-polarity").select_option("暗前景")
    expect(page.locator("#metricGrid")).to_contain_text("45.00°")
    page.locator("#field-loss").select_option("L1")
    page.locator("#field-point_cap").fill("8")
    expect(page.locator("#metricGrid")).to_contain_text("8 / 100")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    save("#saveReport", "web.json")
    save("#save", "recipe.json")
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
    assert (
        live["1"]["params"]
        == json.loads((folder / "recipe.json").read_text())["steps"][0]["params"]
        == dict(level=127, loss="L1", point_cap=8, polarity="暗前景")
    )
    assert live["1"]["mean_abs_distance_px"] < 1e-4 and not errors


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
