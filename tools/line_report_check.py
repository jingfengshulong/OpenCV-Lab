"""Browser line report and PNG/JSON comparison with exported Python."""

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
    source = np.zeros((160, 220), np.uint8)
    cv2.line(source, (15, 20), (200, 20), 255, 4)
    cv2.line(source, (20, 55), (100, 135), 255, 4)
    cv2.line(source, (180, 50), (180, 140), 255, 4)
    cv2.imwrite(str(folder / "source.png"), source)

    def save(button, filename):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / filename)

    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    for key, title, color in (
        ("lines", "概率霍夫线段", (15, 45, 255)),
        ("lsd", "LSD 亚像素线段", (190, 55, 255)),
    ):
        page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=" + key)
        expect(page.locator("#metricTitle")).to_have_text(title + " · 像素测量")
        page.locator("#file").set_input_files(folder / "source.png")
        expect(page.locator("#name")).to_have_text("source.png")
        expect(page.locator("#metricGrid")).to_contain_text("首条长度")
        initial = assert_geometry_csv(page, folder, key)
        assert initial["drawn_count"] > 0
        edit_and_assert_invalidated(page, "#field-length", "500")
        expect(page.locator("#metricNote")).to_contain_text("没有符合")
        assert_geometry_csv(page, folder, key, 0)
        edit_and_assert_invalidated(page, "#field-length", "20")
        if key == "lines":
            page.locator("#field-votes").fill("15")
        else:
            page.locator("#field-count").fill("2")
        expect(page.locator("#metricGrid")).to_contain_text("首条长度")
        live_csv = assert_geometry_csv(page, folder, key, 2 if key == "lsd" else None)
        assert live_csv["drawn_count"] > 0
        expect(page.locator("#geometryRows tr").first).to_be_visible()
        save("#download", f"{key}-web.png")
        save("#saveReport", f"{key}-web.json")
        page.locator("#python").click()
        save("#savePy", f"{key}-export.py")
        subprocess.run(
            [
                sys.executable,
                "-I",
                f"{key}-export.py",
                "source.png",
                f"{key}-offline.png",
                "--report",
                f"{key}-offline.json",
            ],
            cwd=folder,
            check=True,
            timeout=30,
        )
        assert (folder / f"{key}-web.png").read_bytes() == (
            folder / f"{key}-offline.png"
        ).read_bytes()
        live = json.loads((folder / f"{key}-web.json").read_text())
        assert live == json.loads((folder / f"{key}-offline.json").read_text())
        report = live["1"]
        assert report == live_csv
        assert report["drawn_count"] == len(report["segments"]) > 0
        if key == "lsd":
            assert report["drawn_count"] == 2 and report["truncated"]
        overlay = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        for rec in report["segments"]:
            cv2.line(
                overlay,
                tuple(rec["drawn_start_xy"]),
                tuple(rec["drawn_end_xy"]),
                color,
                2,
                cv2.LINE_AA,
            )
        decoded = cv2.imread(str(folder / f"{key}-web.png"))
        np.testing.assert_array_equal(overlay, decoded)
    # Both measured steps remain available in the all-step JSON, while the
    # CSV follows the selected step and disappears on an ordinary image step.
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=lines")
    expect(page.locator("#download")).to_be_enabled()
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    recipe = {
        "version": 1,
        "steps": [
            {"op": "grayscale", "enabled": True, "params": {}},
            {
                "op": "lines",
                "enabled": True,
                "params": {"votes": 15, "length": 20, "gap": 5},
            },
            {
                "op": "lsd",
                "enabled": True,
                "params": {"length": 20, "angle": 22.5, "count": 2},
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
    assert assert_geometry_csv(page, folder, "lines", step=2)["drawn_count"] > 0
    all_reports = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    assert set(all_reports) == {"2", "3"}
    rows.nth(2).click()
    assert_geometry_csv(page, folder, "lsd", step=3, expected_count=2)
    rows.nth(0).click()
    expect(page.locator("#download")).to_be_enabled()
    expect(page.locator("#saveGeometryCsv")).to_be_hidden()
    expect(page.locator("#saveGeometryCsv")).to_be_disabled()
    expect(page.locator("#geometryTable")).to_be_hidden()
    expect(page.locator("#geometryRows tr")).to_have_count(0)
    # A larger independent fixture forces several pages in real Chromium.
    dense = np.zeros((500, 520), np.uint8)
    for y in range(15, 490, 22):
        cv2.line(dense, (15, y), (505, y), 255, 3)
    cv2.imwrite(str(folder / "dense.png"), dense)
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=lines")
    expect(page.locator("#download")).to_be_enabled()
    page.locator("#file").set_input_files(folder / "dense.png")
    expect(page.locator("#name")).to_have_text("dense.png")
    expect(page.locator("#download")).to_be_enabled()
    dense_report = assert_geometry_csv(page, folder, "lines")
    assert dense_report["drawn_count"] > 24
    edit_and_assert_invalidated(page, "#field-length", "500")
    expect(page.locator("#metricNote")).to_contain_text("没有符合")
    assert_geometry_csv(page, folder, "lines", 0)
    assert not errors, errors
    print(
        "Chromium: both line reports respond to controls; CSV rows match report before/after edits; exported PNG and report match, and report endpoints reconstruct overlay."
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
