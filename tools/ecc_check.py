"""Live ECC controls, error recovery, ground-truth shift and byte-exact downloads."""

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
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=ecc_align")
    expect(page.locator("#metricTitle")).to_contain_text("ECC 强度配准", timeout=20000)
    expect(page.locator("#templateName")).to_contain_text("逆时针 2°")
    expect(page.locator("#metricNote")).to_contain_text("迭代上限")

    def upload(id, name, a):
        page.locator(id).set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", a)[1].tobytes(),
            )
        )

    def get(id, name):
        with page.expect_download() as event:
            page.locator(id).click()
        event.value.save_as(folder / name)

    a = np.zeros((96, 139, 3), np.uint8)
    cv2.line(a, (21, 42), (101, 53), (101, 255, 90), 4)
    cv2.circle(a, (82, 65), 10, (220, 153, 71), -1)
    cv2.rectangle(a, (32, 16), (63, 33), (255, 101, 203), -1)
    b = np.zeros_like(a)
    b[:-2, 3:] = a[2:, :-3]
    upload("#file", "源.png", a)
    expect(page.locator("#notice")).to_contain_text("两图尺寸不同")
    upload("#templateFile", "空白.png", np.zeros_like(a))
    expect(page.locator("#notice")).to_contain_text("二维纹理不足")
    expect(page.locator("#download")).to_be_disabled()
    upload("#templateFile", "右3上2.png", b)
    expect(page.locator("#templateName")).to_contain_text("右3上2.png")
    page.locator("#field-motion").select_option(label="平移")
    page.locator("#field-iterations").fill("37")
    page.locator("#field-precision").fill("6")
    page.locator("#field-gauss").fill("3")
    expect(page.locator("#metricGrid")).to_contain_text("37 / 1e-6")
    expect(page.locator("#metricGrid")).to_contain_text("3 × 3")
    expect(page.locator("#metricTitle")).to_contain_text("平移")
    expect(page.locator("#notice")).to_be_hidden()
    page.locator("#transform summary").click()
    expect(page.locator("#matrix")).to_be_visible()
    for button, name in [
        ("#source", "a.png"),
        ("#saveTemplate", "b.png"),
        ("#download", "map.png"),
        ("#saveReport", "web.json"),
    ]:
        get(button, name)
    expect(page.locator("#metricGrid")).to_contain_text("有效区灰度 RMSE / PSNR")
    page.click("#scan")
    page.select_option("#variable", "iterations")
    page.fill("#values", "35, 36, 37")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("3 / 3 组有效", timeout=20000)
    for key in (
        "coverage",
        "valid_pixels",
        "mae_gray",
        "mse_gray",
        "rmse_gray",
        "psnr_gray_db",
    ):
        page.select_option("#scanMetric", label="第 1 步 · ecc_align · " + key)
    page.click("#exitBoard")
    page.locator("#python").click()
    get("#savePy", "standalone.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "standalone.py",
            "a.png",
            "offline.png",
            "--template",
            "b.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=60,
    )
    assert (folder / "map.png").read_bytes() == (folder / "offline.png").read_bytes()
    report = json.loads((folder / "web.json").read_text())
    assert report == json.loads((folder / "offline.json").read_text())
    d = report["1"]
    matrix = np.array(d["matrix"])
    assert d["matrix_direction"] == "input_to_reference" and d["ecc"] > 0.99
    assert np.max(abs(matrix - [[1, 0, 3], [0, 1, -2], [0, 0, 1]])) < 0.08
    assert cv2.norm(
        cv2.imread(str(folder / "map.png")), b, cv2.NORM_L1
    ) < 0.04 * cv2.norm(a, b, cv2.NORM_L1)
    assert not errors, errors
    print(
        "Chromium ECC: rotated demo, invalid/recovered uploads, all four controls, +3/−2 px independent shift, exact exported PNG/JSON."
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
