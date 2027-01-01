"""Real browser SSIM gallery, parameter changes, error recovery, PNG/Python/JSON."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=ssim_map")
    expect(page.locator("#metricTitle")).to_contain_text("结构相似度")
    expect(page.locator("#templateName")).to_contain_text("虚焦")
    expect(page.locator("#metricNote")).to_contain_text("中灰=0")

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

    # Period-2 opposing checkerboards: reflected borders preserve their period.
    a = np.uint8(np.indices((43, 67)).sum(0) % 2 * 255)
    upload("#file", "棋盘.png", a)
    expect(page.locator("#inMeta")).to_contain_text("67 × 43")
    expect(page.locator("#notice")).to_contain_text("两图尺寸不同")
    expect(page.locator("#download")).to_be_disabled()
    upload("#templateFile", "反相.png", 255 - a)
    expect(page.locator("#templateName")).to_contain_text("反相.png")
    page.locator("#field-window").fill("5")
    page.locator("#field-sigma").fill("0.5")
    expect(page.locator("#metricGrid")).to_contain_text("5 × 5 / 0.5")
    expect(page.locator("#notice")).to_be_hidden()
    for button, name in [
        ("#source", "a.png"),
        ("#saveTemplate", "b.png"),
        ("#download", "map.png"),
        ("#saveReport", "web.json"),
    ]:
        get(button, name)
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
    delta = np.arange(-2, 3)
    k = np.exp(-(delta**2) / (2 * 0.5**2))
    w = np.outer(k, k) / k.sum() ** 2
    mean = float(w[(delta[:, None] + delta[None, :]) % 2 == 1].sum()) * 255
    other = 255 - mean
    var = mean * other
    expected = (
        (2 * mean * other + 2.55**2)
        / (mean**2 + other**2 + 2.55**2)
        * (-2 * var + 7.65**2)
        / (2 * var + 7.65**2)
    )
    assert abs(d["mean_ssim"] - expected) < 1e-12 and d["pixels"] == a.size
    assert np.all(
        cv2.imread(str(folder / "map.png"), 0) == round(127.5 * (1 + expected))
    )
    page.locator("#close").click()
    page.locator("#scan").click()
    page.locator("#values").fill("3,5,7")
    page.locator("#startScan").click()
    expect(page.locator("#feedback")).to_contain_text("3 / 3 组有效")
    page.select_option("#scanMetric", label="第 1 步 · ssim_map · mean_ssim")
    get("#saveTable", "scan.json")
    scan = json.loads((folder / "scan.json").read_text())
    assert scan["metric"] == {"step": 1, "op": "ssim_map", "field": "mean_ssim"}
    assert scan["results"][1]["parameters"] == {"window": 5}
    assert abs(scan["results"][1]["value"] - expected) < 1e-12
    assert not errors, errors
    print(
        "Chromium SSIM: sample, grid mismatch/recovery, live window/sigma, independent checkerboard oracle metric sweep, exact PNG/JSON offline reproduction."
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
