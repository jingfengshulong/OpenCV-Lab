"""Real browser slider, PNG and standalone Python parity on a cached current step."""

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
    source = np.random.default_rng(93).integers(0, 256, (80, 120, 3), np.uint8)
    cv2.imwrite(str(folder / "src.png"), source)
    steps = [
        dict(op="median", enabled=True, params=dict(k=3)),
        dict(op="resize", enabled=True, params=dict(percent=50, interp="区域")),
        dict(op="invert", enabled=True, params={}),
    ]
    (folder / "recipe.json").write_text(json.dumps(dict(version=1, steps=steps)))
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    loc = page.locator
    expect(loc("#compare")).to_be_enabled()
    loc("#file").set_input_files(folder / "src.png")
    expect(loc("#name")).to_have_text("src.png")
    loc("#json").set_input_files(folder / "recipe.json")
    rows = loc("#steps button")
    expect(rows).to_have_count(3)
    rows.nth(1).click()
    loc("#intermediate").click()
    expect(loc("#status")).to_have_text("已更新 · 第 2 步")
    expect(loc("#outMeta")).to_contain_text("60 × 40")

    def download(button, name):
        with page.expect_download() as event:
            loc(button).click()
        path = folder / name
        event.value.save_as(path)
        return path

    for pct, width, height in [(75, 90, 60), (60, 72, 48)]:
        loc("#field-percent").fill(str(pct))
        expect(loc("#outMeta")).to_contain_text(f"{width} × {height}")
        expect(rows.first).to_contain_text("复用")
        expect(rows.nth(1)).not_to_contain_text("复用")
        expect(rows.last).not_to_contain_text("复用")
        middle = cv2.resize(
            cv2.medianBlur(source, 3), (width, height), interpolation=cv2.INTER_AREA
        )
        np.testing.assert_array_equal(
            cv2.imread(str(download("#download", "mid.png"))), middle
        )
    # Python downloaded while viewing an intermediate must still produce the final.
    loc("#python").click()
    script = download("#savePy", "lab.py")
    loc("#close").click()
    subprocess.run(
        [sys.executable, "-I", str(script), "src.png", "out.png"],
        cwd=folder,
        check=True,
    )
    np.testing.assert_array_equal(cv2.imread(str(folder / "out.png")), 255 - middle)
    loc("#final").click()
    expect(loc("#status")).to_have_text("已更新 · 最终结果")
    np.testing.assert_array_equal(
        cv2.imread(str(download("#download", "final.png"))), 255 - middle
    )
    assert not errors, errors
    print(
        "Two resized intermediate previews + PNGs match independent OpenCV; intermediate-view Python and final download match the final inverted image."
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        run(browser.new_page(accept_downloads=True), Path(tmp))
        browser.close()
