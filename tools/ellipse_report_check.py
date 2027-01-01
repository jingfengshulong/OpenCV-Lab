"""Chromium ellipse geometry, fit cap and independent replay."""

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
    a = np.zeros((240, 320), np.uint8)
    cv2.ellipse(a, (90, 100), (48, 25), 30, 0, 360, 255, -1)
    cv2.ellipse(a, (235, 155), (36, 15), 110, 0, 360, 255, -1)
    cv2.imwrite(str(folder / "source.png"), a)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=ellipse_fit")
    expect(page.locator("#metricTitle")).to_have_text("椭圆拟合 · 像素测量")
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    grid = page.locator("#metricGrid")
    expect(grid).to_contain_text("2 / 2 / 2")
    expect(page.locator("#saveGeometryCsv")).to_be_enabled()
    edit_and_assert_invalidated(page, "#field-area", "30000")
    expect(grid).to_contain_text("2 / 0 / 0")
    expect(page.locator("#metricNote")).to_contain_text("没有符合")
    assert_geometry_csv(page, folder, "ellipse_fit", 0)
    edit_and_assert_invalidated(page, "#field-area", "120")
    page.locator("#field-limit").fill("1")
    expect(grid).to_contain_text("2 / 2 / 1")
    expect(page.locator("#metricNote")).to_contain_text("已达到拟合尝试上限")
    csv_report = assert_geometry_csv(page, folder, "ellipse_fit", 1)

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
    assert live["1"] == csv_report
    row = live["1"]["ellipses"][0]
    assert live["1"]["truncated"] and live["1"]["drawn_count"] == 1
    np.testing.assert_allclose(
        [
            *row["center_xy"],
            row["major_diameter_px"],
            row["minor_diameter_px"],
            row["major_orientation_deg"],
        ],
        [90, 100, 96, 50, 30],
        atol=1.2,
    )
    # Generate an independent many-object image to exercise paging.
    dense = np.zeros((400, 400), np.uint8)
    for y in range(40, 380, 80):
        for x in range(40, 380, 80):
            cv2.ellipse(dense, (x, y), (20, 12), 30, 0, 360, 255, -1)
    cv2.imwrite(str(folder / "dense.png"), dense)
    page.locator("#file").set_input_files(folder / "dense.png")
    expect(page.locator("#name")).to_have_text("dense.png")
    page.locator("#field-limit").fill("30")
    expect(grid).to_contain_text("25 / 25 / 25")
    assert_geometry_csv(page, folder, "ellipse_fit", 25)
    # Recipe step change must clear stale ellipse/CSV and restore the data
    # for the newly selected measured step, using the correct step index.
    recipe = {
        "version": 1,
        "steps": [
            {"op": "grayscale", "enabled": True, "params": {}},
            {
                "op": "ellipse_fit",
                "enabled": True,
                "params": {"level": 127, "area": 120, "limit": 30},
            },
            {
                "op": "polar_lines",
                "enabled": True,
                "params": {"rho_step": 1, "theta_step": 1, "votes": 55, "maximum": 10},
            },
        ],
    }
    with page.expect_response("**/api/recipe"):
        page.set_input_files(
            "#json",
            {
                "name": "geometry.json",
                "mimeType": "application/json",
                "buffer": json.dumps(recipe).encode(),
            },
        )
    rows = page.locator("#steps button")
    expect(rows).to_have_count(3)
    rows.nth(1).click()
    assert_geometry_csv(page, folder, "ellipse_fit", 25, step=2)
    rows.nth(2).click()
    assert_geometry_csv(page, folder, "polar_lines", step=3)
    rows.nth(0).click()
    expect(page.locator("#download")).to_be_enabled()
    expect(page.locator("#geometryTable")).to_be_hidden()
    expect(page.locator("#saveGeometryCsv")).to_be_hidden()
    assert not errors, errors
    print(
        "Chromium: measured two ellipses, area threshold none then limit one; known geometry; standalone PNG/JSON exact."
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
