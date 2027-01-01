"""Real Chromium: polar (not segment) reports, tuning and isolated replay."""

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
    cv2.line(source, (25, 40), (300, 40), 255, 2)
    cv2.line(source, (60, 65), (60, 225), 255, 2)
    cv2.line(source, (125, 70), (275, 220), 255, 2)
    cv2.imwrite(str(folder / "source.png"), source)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=polar_lines")
    expect(page.locator("#metricTitle")).to_have_text("标准霍夫直线 · ρ / θ")
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    grid = page.locator("#metricGrid")
    expect(page.locator("#saveGeometryCsv")).to_be_enabled()
    edit_and_assert_invalidated(page, "#field-votes", "2000")
    expect(grid).to_contain_text("0 / 0 / 0")
    assert_geometry_csv(page, folder, "polar_lines", 0)
    edit_and_assert_invalidated(page, "#field-votes", "55")
    expect(grid).to_contain_text("首条法线 θ")
    page.locator("#field-maximum").fill("6")
    expect(grid).to_contain_text(" / 6 / 6")
    expect(page.locator("#metricNote")).to_contain_text("已达到检查上限")
    csv_report = assert_geometry_csv(page, folder, "polar_lines", 6)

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
    r = live["1"]
    assert r["detected_count"] > r["examined_count"] == r["drawn_count"] == 6
    angles = [line["normal_angle_deg"] for line in r["polar_lines"]]
    assert all(any(abs(x - theta) < 0.1 for x in angles) for theta in (0, 90, 135))
    # On a narrow synthetic image a coarser rho bin lies outside the
    # image. The peak still belongs in both CSV and table with empty endpoints.
    edge = np.zeros((150, 40), np.uint8)
    cv2.line(edge, (39, 0), (39, 149), 255, 1)
    cv2.imwrite(str(folder / "edge.png"), edge)
    page.locator("#file").set_input_files(folder / "edge.png")
    expect(page.locator("#name")).to_have_text("edge.png")
    page.locator("#field-rho_step").fill("4")
    page.locator("#field-votes").fill("20")
    page.locator("#field-maximum").fill("100")
    expect(grid).to_contain_text("2 / 2 / 1")
    outside = assert_geometry_csv(page, folder, "polar_lines", 2)
    assert outside["examined_count"] > outside["drawn_count"]
    assert any(rec["drawn_start_xy"] is None for rec in outside["polar_lines"])
    assert not errors, errors
    print(
        "Chromium: vote threshold no-hit then hits, cap six, normal angles 0/90/135°, polar CSV/table parity, isolated PNG/JSON exact."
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
