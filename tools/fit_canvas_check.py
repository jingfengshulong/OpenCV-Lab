"""启动 app.py 后，验收定尺寸适配图鉴、实时切换补边和裁切、错误恢复及独立脚本复现。"""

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
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(os.environ.get("LAB_URL", "http://127.0.0.1:8765") + "/?demo=fit_canvas")
    expect(page.locator("#metricTitle")).to_contain_text("画布适配 · 等比补边")
    expect(page.locator("#metricGrid")).to_contain_text("实际缩放")

    def get(button, filename):
        with page.expect_download() as event:
            page.locator("#" + button).click()
        event.value.save_as(folder / filename)

    def upload(selector, name, data):
        page.locator(selector).set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", data)[1].tobytes(),
            )
        )

    source = np.random.default_rng(8).integers(256, size=(5, 11, 3), dtype=np.uint8)
    upload("#file", "stripes.png", source)
    expect(page.locator("#inMeta")).to_contain_text("11 × 5")
    page.locator("#field-width").fill("7")
    page.locator("#field-height").fill("7")
    page.locator("#field-fill").fill("63")
    expect(page.locator("#metricGrid")).to_contain_text("11×5 → 7×3 → 7×7")
    get("download", "pad.png")
    padded = cv2.imread(str(folder / "pad.png"))
    assert np.all(padded[[0, 1, 5, 6]] == 63)
    page.locator("#field-mode").select_option("等比裁切")
    page.locator("#field-interpolation").select_option("最近邻")
    page.locator("#field-height").fill("4096")
    expect(page.locator("#notice")).to_contain_text("中间图")
    expect(page.locator("#download")).to_be_disabled()
    page.locator("#field-height").fill("7")
    expect(page.locator("#metricTitle")).to_contain_text("等比裁切")
    expect(page.locator("#metricGrid")).to_contain_text("11×5 → 15×7 → 7×7")
    get("source", "source.png")
    get("download", "web.png")
    get("saveReport", "web.json")
    report = json.loads((folder / "web.json").read_text(encoding="utf-8"))
    row = report["1"]
    assert row["crop_ltrb"] == [4, 0, 4, 0] and row["offset_xy"] == [-4, 0]
    assert row["params"]["interpolation"] == "最近邻"
    expected = cv2.resize(source, (15, 7), interpolation=cv2.INTER_NEAREST)[:, 4:11]
    assert np.array_equal(expected, cv2.imread(str(folder / "web.png")))
    page.locator("#python").click()
    get("savePy", "recipe.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "recipe.py",
            "source.png",
            "cli.png",
            "--report",
            "cli.json",
        ],
        cwd=folder,
        check=True,
        timeout=60,
    )
    assert (folder / "web.png").read_bytes() == (folder / "cli.png").read_bytes()
    assert report == json.loads((folder / "cli.json").read_text(encoding="utf-8"))
    assert not errors, errors
    print(
        "真实浏览器：图鉴跳转、自选图片、补边裁切、超限恢复、参考像素及离线 PNG/JSON 均通过"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(20000)
        verify(page, Path(temp))
        browser.close()
