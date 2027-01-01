"""Chromium Hough measurements, adjustment and standalone PNG/JSON parity."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from geometry_csv_check import assert_geometry_csv, edit_and_assert_invalidated
from playwright.sync_api import expect, sync_playwright


def verify(page, folder):
    source = np.zeros((240, 320), np.uint8)
    for x, y, r in [(70, 85, 31), (225, 155, 46)]:
        cv2.circle(source, (x, y), r, 255, -1)
    cv2.imwrite(str(folder / "source.png"), source)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=circles")
    expect(page.locator("#metricTitle")).to_have_text("霍夫圆检测 · 像素测量")
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    page.locator("#field-min_r").fill("24")
    page.locator("#field-max_r").fill("56")
    page.locator("#field-spacing").fill("70")
    page.locator("#field-edge").fill("60")
    page.locator("#field-votes").fill("20")
    expect(page.locator("#metricTitle")).to_have_text("霍夫圆检测 · 像素测量")
    expect(page.locator("#metricGrid")).to_contain_text("2 / 2")
    expect(page.locator("#metricGrid")).to_contain_text("首个直径")
    initial = assert_geometry_csv(page, folder, "circles", 2)
    edit_and_assert_invalidated(page, "#field-votes", "150")
    expect(page.locator("#metricGrid")).to_contain_text("0 / 0")
    expect(page.locator("#metricNote")).to_contain_text("未检出")
    assert_geometry_csv(page, folder, "circles", 0)
    edit_and_assert_invalidated(page, "#field-votes", "20")
    expect(page.locator("#metricGrid")).to_contain_text("2 / 2")
    assert assert_geometry_csv(page, folder, "circles", 2) == initial

    def save(button, filename):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / filename)

    save("#download", "web.png")
    save("#saveReport", "web.json")
    page.locator("#python").click()
    save("#savePy", "export.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "export.py",
            "source.png",
            "offline.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "web.png").read_bytes() == (folder / "offline.png").read_bytes()
    live = json.loads((folder / "web.json").read_text())
    assert live == json.loads((folder / "offline.json").read_text())
    r = live["1"]
    assert r["detected_count"] == r["drawn_count"] == 2
    expected = [(70, 85, 31), (225, 155, 46)]
    for rec, (x, y, radius) in zip(
        sorted(r["circles"], key=lambda rec: rec["center_xy"][0]), expected, strict=True
    ):
        assert np.linalg.norm(np.array(rec["center_xy"]) - [x, y]) < 3
        assert abs(rec["radius_px"] - radius) < 3
        assert abs(rec["diameter_px"] - 2 * rec["radius_px"]) < 0.0011
    assert not errors, errors
    print(
        "Chromium: two independently drawn circles measured; vote changes show zero then two; CSV matches JSON; PNG and JSON match isolated Python."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(20000)
        verify(page, Path(temp))
        browser.close()
