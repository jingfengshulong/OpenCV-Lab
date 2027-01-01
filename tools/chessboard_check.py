"""Chromium: full pattern, wrong dimensions and exact report/export."""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from geometry_csv_check import edit_and_assert_invalidated
from playwright.sync_api import expect, sync_playwright


def assert_chessboard_exports(page, folder, expected, step=1):
    button = page.locator("#saveGeometryCsv")
    expect(button).to_be_enabled()
    requests = []

    def observe(req):
        if req.url.endswith("/api/render"):
            requests.append(req.url)

    page.on("request", observe)
    try:
        for locator, name in (
            ("#saveGeometryCsv", f"step-{step}-chessboard_corners.csv"),
            ("#saveReport", "features.json"),
        ):
            with page.expect_download() as event:
                page.locator(locator).click()
            assert event.value.suggested_filename == name
            event.value.save_as(folder / name)
        raw = (folder / f"step-{step}-chessboard_corners.csv").read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf")
        report = json.loads((folder / "features.json").read_text())[str(step)]
        with (folder / f"step-{step}-chessboard_corners.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            assert reader.fieldnames == [
                "step",
                "point_index",
                "detection_row_index",
                "detection_col_index",
                "input_width_px",
                "input_height_px",
                "pattern_inner_cols",
                "pattern_inner_rows",
                "expected_corners",
                "detected_corners",
                "x_px",
                "y_px",
            ]
        assert (
            len(rows)
            == len(report["corners_xy"])
            == expected
            == report["detected_corners"]
        )
        cols, count_rows = report["pattern_inner_cols_rows"]
        for i, (row, xy) in enumerate(zip(rows, report["corners_xy"], strict=True)):
            numbers = [
                step,
                i + 1,
                i // cols + 1,
                i % cols + 1,
                *report["input_wh"],
                cols,
                count_rows,
                report["expected_corners"],
                expected,
                *xy,
            ]
            assert [float(v) for v in row.values()] == numbers
        details = page.locator("#geometryTable")
        expect(details).to_be_visible()
        if not details.evaluate("el => el.open"):
            page.locator("#geometryTableTitle").click()
        expect(page.locator("#geometryTableTitle")).to_contain_text(
            f"{expected} 个内角点"
        )
        expect(page.locator("#geometryTableHint")).to_contain_text("方向有歧义")
        assert page.locator("#geometryColumns th").all_text_contents() == [
            "编号",
            "检测行",
            "检测列",
            "x · px",
            "y · px",
        ]
        prev, nxt = (page.locator("#geometryPrev"), page.locator("#geometryNext"))
        visible = page.locator("#geometryRows tr")
        expect(prev).to_be_disabled()
        if not expected:
            expect(visible).to_have_count(0)
            expect(page.locator("#geometryPage")).to_have_text("0 / 0")
            expect(nxt).to_be_disabled()
        for start in range(0, expected, 12):
            stop = min(start + 12, expected)
            expect(page.locator("#geometryPage")).to_contain_text(
                f"{start + 1}–{stop} / {expected}"
            )
            expect(visible).to_have_count(stop - start)
            for i in range(start, stop):
                cells = visible.nth(i - start).locator("th,td").all_text_contents()
                assert [float(v) for v in cells] == [
                    i + 1,
                    i // cols + 1,
                    i % cols + 1,
                    *report["corners_xy"][i],
                ]
            if stop < expected:
                nxt.focus()
                nxt.press("Enter")
        expect(nxt).to_be_disabled()
        if expected > 12:
            expect(prev).to_be_focused()
            for _ in range((expected - 1) // 12):
                prev.press("Enter")
            expect(prev).to_be_disabled()
            expect(nxt).to_be_focused()
        assert not requests, requests
        return report
    finally:
        page.remove_listener("request", observe)


def verify(page, folder):
    expect.set_options(timeout=20000)
    a = np.full((240, 320), 255, np.uint8)
    for y in range(7):
        for x in range(10):
            if (x + y) % 2 == 0:
                a[22 + y * 24 : 22 + (y + 1) * 24, 30 + x * 24 : 30 + (x + 1) * 24] = 24
    cv2.imwrite(str(folder / "input.png"), a)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(
        os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=chessboard_corners"
    )
    expect(page.locator("#metricTitle")).to_have_text("棋盘格 · 完整内角点")
    expect(page.locator("#metricGrid")).to_contain_text("54 / 54")
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    assert_chessboard_exports(page, folder, 54)
    edit_and_assert_invalidated(page, "#field-cols", "10")
    expect(page.locator("#metricGrid")).to_contain_text("0 / 60")
    expect(page.locator("#metricGrid")).to_contain_text("未检出")
    assert_chessboard_exports(page, folder, 0)
    edit_and_assert_invalidated(page, "#field-cols", "9")
    page.locator("#field-refine").select_option("原生检测")
    expect(page.locator("#metricGrid")).to_contain_text("54 / 54")
    expect(page.locator("#metricGrid")).to_contain_text("原生")
    assert_chessboard_exports(page, folder, 54)
    edit_and_assert_invalidated(page, "#field-refine", "亚像素")
    expect(page.locator("#metricGrid")).to_contain_text("亚像素")

    final_report = assert_chessboard_exports(page, folder, 54)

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
    assert live["1"]["found"] and live["1"]["detected_corners"] == 54
    assert live["1"]["params"] == dict(cols=9, rows=6, refine="亚像素")
    assert live["1"] == final_report
    recipe = {
        "version": 1,
        "steps": [
            {"op": "grayscale", "enabled": True, "params": {}},
            {
                "op": "chessboard_corners",
                "enabled": True,
                "params": dict(cols=9, rows=6, refine="亚像素"),
            },
        ],
    }
    with page.expect_response("**/api/recipe"):
        page.locator("#json").set_input_files(
            {
                "name": "two-steps.json",
                "mimeType": "application/json",
                "buffer": json.dumps(recipe).encode(),
            }
        )
    steps = page.locator("#steps button")
    expect(steps).to_have_count(2)
    steps.nth(1).click()
    assert_chessboard_exports(page, folder, 54, step=2)
    cleared = steps.nth(0).evaluate(
        """el => { el.click(); const b=document.getElementById('saveGeometryCsv'),d=document.getElementById('geometryTable');return b.hidden&&b.disabled&&!b.onclick&&d.hidden&&!document.getElementById('geometryRows').children.length; }"""
    )
    assert cleared
    expect(page.locator("#download")).to_be_enabled()
    expect(page.locator("#saveGeometryCsv")).to_be_hidden()
    steps.nth(1).click()
    assert_chessboard_exports(page, folder, 54, step=2)
    # Independently batch-process exactly the uploaded image and equivalent recipe.
    # All browser per-point columns must agree with the appended batch CSV fields.
    source_dir, target_dir = folder / "batch-source", folder / "batch-results"
    source_dir.mkdir()
    shutil.copy2(folder / "input.png", source_dir / "input.png")
    recipe_path = folder / "batch-recipe.json"
    recipe_path.write_text(json.dumps(recipe))
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            str(root / "batch.py"),
            str(recipe_path),
            str(source_dir),
            str(target_dir),
            "--reports",
        ],
        check=True,
        timeout=40,
    )
    summary = folder / "batch.csv"
    subprocess.run(
        [
            sys.executable,
            str(root / "summarize_batch.py"),
            str(target_dir / "manifest.jsonl"),
            str(summary),
            "--geometry",
        ],
        check=True,
        timeout=20,
    )
    with summary.open(encoding="utf-8-sig", newline="") as f:
        batch_rows = list(csv.DictReader(f))
    with (folder / "step-2-chessboard_corners.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        browser_rows = list(csv.DictReader(f))
    assert len(batch_rows) == len(browser_rows) == 54
    for batch_row, browser_row in zip(batch_rows, browser_rows, strict=True):
        assert (
            batch_row["input"] == "input.png"
            and batch_row["op"] == "chessboard_corners"
            and batch_row["state"] == "object"
        )
        assert all(
            float(batch_row[key]) == float(value) for key, value in browser_row.items()
        )
    assert not errors, errors


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(20000)
        verify(page, Path(tmp))
        browser.close()
