"""启动 app.py 后，验收双图剪影图鉴样例、即时调参、错误恢复和下载复现。"""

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
    page.goto("http://127.0.0.1:8765/?demo=shape_compare")
    expect(page.locator("#metricTitle")).to_contain_text("剪影距离 · I1")
    expect(page.locator("#metricGrid")).to_contain_text("外轮廓距离")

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

    source = np.full((91, 122), 35, np.uint8)
    triangle = np.int32([[12, 5], [65, 81], [108, 72]])
    cv2.fillPoly(source, [triangle], 175)
    ref = np.full((112, 83), 241, np.uint8)
    cv2.rectangle(ref, (0, 18), (53, 72), 80, -1)
    upload("#file", "triangle.png", source)
    expect(page.locator("#inMeta")).to_contain_text("122 × 91")
    upload("#templateFile", "square.png", ref)
    expect(page.locator("#templateName")).to_contain_text("square.png")
    page.locator("#field-ref_side").select_option("暗前景")
    page.locator("#field-ref_level").fill("70")
    expect(page.locator("#notice")).to_contain_text("参考图分割后")
    expect(page.locator("#download")).to_be_disabled()
    expect(page.locator("#metrics")).to_be_hidden()
    page.locator("#field-ref_level").fill("80")
    page.locator("#field-level").fill("140")
    page.locator("#field-method").select_option("I3")
    expect(page.locator("#metricTitle")).to_contain_text("剪影距离 · I3")
    expect(page.locator("#metricNote")).to_contain_text("参考轮廓触边")
    expect(page.locator("#notice")).to_be_hidden()
    get("source", "source.png")
    get("saveTemplate", "ref.png")
    get("download", "web.png")
    get("saveReport", "web.json")
    report = json.loads((folder / "web.json").read_text(encoding="utf-8"))
    row = report["1"]
    assert row["distance"] > 0 and row["source"]["size"] == [122, 91]
    assert row["reference"]["bbox"] == [0, 18, 54, 55]
    assert row["method"] == "I3" and row["params"]["level"] == 140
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
        "真实浏览器：图鉴跳转、双图上传、阈值极性、错误恢复、触边警告、I3 及离线 PNG/JSON 均通过"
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
