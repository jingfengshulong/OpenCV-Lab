"""启动 app.py 后，验收双图掩码评估图鉴样例、即时调参、错误恢复和下载复现。"""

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
    page.goto("http://127.0.0.1:8765/?demo=mask_metrics")
    expect(page.locator("#metricTitle")).to_contain_text("掩码评估 · 预测对标注")
    expect(page.locator("#metricGrid")).to_contain_text("召回率 Recall")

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

    # 单元格各 20×20 像素，真值 TP/FP/FN/TN = 2/1/2/3 格。
    source = np.repeat(
        np.repeat(np.uint8([[141, 141, 141, 140], [140, 140, 140, 140]]), 20, 0), 20, 1
    )
    ref = np.repeat(
        np.repeat(np.uint8([[65, 65, 66, 65], [65, 66, 66, 66]]), 20, 0), 20, 1
    )
    upload("#file", "prediction.png", source)
    expect(page.locator("#inMeta")).to_contain_text("80 × 40")
    upload("#templateFile", "wrong-grid.png", ref.T)
    expect(page.locator("#templateName")).to_contain_text("wrong-grid.png")
    expect(page.locator("#notice")).to_contain_text("两图尺寸不同")
    expect(page.locator("#download")).to_be_disabled()
    expect(page.locator("#metrics")).to_be_hidden()
    upload("#templateFile", "annotation.png", ref)
    expect(page.locator("#templateName")).to_contain_text("annotation.png")
    page.locator("#field-level").fill("255")
    page.locator("#field-ref_level").fill("255")
    expect(page.locator("#metricGrid")).to_contain_text("未定义")
    page.locator("#field-ref_side").select_option("暗前景")
    page.locator("#field-ref_level").fill("65")
    page.locator("#field-level").fill("140")
    expect(page.locator("#metricGrid")).to_contain_text("66.7%")
    expect(page.locator("#notice")).to_be_hidden()
    get("source", "source.png")
    get("saveTemplate", "ref.png")
    get("download", "web.png")
    get("saveReport", "web.json")
    report = json.loads((folder / "web.json").read_text(encoding="utf-8"))
    row = report["1"]
    assert tuple(row[k] for k in ("tp", "fp", "fn", "tn")) == (800, 400, 800, 1200)
    assert tuple(row[k] for k in ("iou", "dice", "precision", "recall")) == (
        2 / 5,
        4 / 7,
        2 / 3,
        1 / 2,
    )
    expected_bgr = np.array(
        [
            [[118, 190, 55], [118, 190, 55], [32, 140, 255], [235, 143, 49]],
            [[235, 143, 49], [44, 40, 36], [44, 40, 36], [44, 40, 36]],
        ],
        np.uint8,
    )
    expected_bgr = np.repeat(np.repeat(expected_bgr, 20, 0), 20, 1)
    assert np.array_equal(cv2.imread(str(folder / "web.png")), expected_bgr)
    page.locator("#python").click()
    get("savePy", "recipe.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "recipe.py",
            "source.png",
            "cli.png",
            "--template",
            "ref.png",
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
        "真实浏览器：图鉴跳转、双图上传、阈值极性、错误恢复、手算混淆矩阵、空集定义 及离线 PNG/JSON 均通过"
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
