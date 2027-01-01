"""Real-browser checks for peak scope, external thresholds, scan and offline exports."""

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
    url = os.getenv("LAB_URL", "http://127.0.0.1:8765")
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))

    def download(button, filename):
        with page.expect_download() as event:
            page.click("#" + button)
        path = folder / filename
        event.value.save_as(path)
        return path

    def report():
        return json.loads(download("saveReport", "web.json").read_text())["1"]

    def replay(external):
        stem = "external-" + page.input_value("#field-method") if external else "same"
        png = download("download", "web.png")
        live = report()
        page.click("#python")
        download("savePy", "export.py")
        subprocess.run(
            [
                sys.executable,
                "-I",
                "export.py",
                "source.png",
                f"{stem}.png",
                "--report",
                f"{stem}.json",
                *(["--template", "patch.png"] if external else []),
            ],
            cwd=folder,
            check=True,
            timeout=40,
        )
        assert png.read_bytes() == (folder / f"{stem}.png").read_bytes()
        assert json.loads((folder / f"{stem}.json").read_text()) == {"1": live}
        page.click("#close")

    a = np.random.default_rng(227).integers(0, 256, (100, 100), np.uint8)
    # Use default template ROI (63,16)-(73,28); plant a second exact match.
    patch = a[16:28, 63:73].copy()
    a[51:63, 21:31] = patch
    cv2.imwrite(str(folder / "source.png"), a)
    page.goto(url + "/?demo=template")
    expect(page.locator("#metricTitle")).to_contain_text("含原模板自身")
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    grid = page.locator("#metricGrid")
    expect(grid).to_contain_text("91 × 89")
    assert report()["candidate_count"] == 91 * 89
    expect(page.locator("#metricTitle")).to_contain_text("含原模板自身")
    page.select_option("#field-view", "查找重复")
    expect(page.locator("#metricTitle")).to_contain_text("仅非重叠位置")
    expect(grid).to_contain_text("21, 51")
    assert report()["candidate_count"] == 91 * 89 - 19 * 23
    replay(False)

    # Distinct external target with slightly perturbed values: high but <1.
    patch = a[76:88, 48:58].copy()
    patch[0, 0] ^= 127
    cv2.imwrite(str(folder / "patch.png"), patch)
    page.goto(url + "/?demo=external_match")
    expect(page.locator("#metricTitle")).to_contain_text("外部模板")
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    page.locator("#templateFile").set_input_files(folder / "patch.png")
    expect(grid).to_contain_text("48, 76")
    assert report()["threshold_passed"] is True
    page.fill("#field-minimum", "1")
    expect(grid).to_contain_text("未达标")
    r = report()
    assert r["threshold_passed"] is False and 0.75 < r["best_score"] < 1
    page.select_option("#field-view", "相关热图")
    expect(page.locator("#outMeta")).to_contain_text("91 × 89")
    assert report()["best_score"] == r["best_score"]
    page.click("#scan")
    page.select_option("#variable", "minimum")
    page.fill("#values", "0, 0.75, 1")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("3 / 3 组有效")
    page.select_option("#scanMetric", label="第 1 步 · external_match · best_score")
    rows = json.loads(download("saveTable", "scan.json").read_text())["results"]
    assert [row["value"] for row in rows] == [r["best_score"]] * 3
    page.click("#exitBoard")
    replay(True)
    for method in ("TM_CCORR_NORMED", "TM_SQDIFF_NORMED"):
        page.select_option("#field-method", method)
        expect(page.locator("#metricNote")).to_contain_text(method)
        raw = cv2.matchTemplate(a, patch, getattr(cv2, method))
        r = report()
        best = float(raw.min()) if method == "TM_SQDIFF_NORMED" else float(raw.max())
        assert r["method"] == method and r["raw_score"] == best
        assert r["best_score"] == (1 - best if method == "TM_SQDIFF_NORMED" else best)
        assert not r["threshold_passed"]
        replay(True)
    assert not errors, errors
    print(
        "Chromium: same/external scopes, heatmaps, nonoverlap peak, threshold/scan; three external methods; all standalone PNG+JSON exact."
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
