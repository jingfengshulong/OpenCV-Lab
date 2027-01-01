"""先启动 python app.py，再运行本脚本验证多图工作流。"""

import os
import shutil

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(page):
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    expect(page.locator("#download")).to_be_enabled(timeout=15000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    rng = np.random.default_rng(348)
    src = rng.integers(80, 110, (70, 100), dtype=np.uint8)
    good = {
        "name": "样本.tiff",
        "mimeType": "image/tiff",
        "buffer": cv2.imencode(".tiff", src)[1].tobytes(),
    }
    bad = {**good, "name": "坏图.png", "buffer": b"bad"}
    page.click("#multiOpen")
    assert {"image/tiff", ".tif", ".tiff"}.issubset(
        page.locator("#multiFiles").get_attribute("accept").split(",")
    )
    with page.expect_file_chooser() as chooser:
        page.click("#multiPick")
    chooser.value.set_files([bad, good])
    status = page.locator("#multiStatus")
    expect(status).to_contain_text("2 张成功，1 张失败")
    cards = page.locator("#multiCards section")
    expect(cards.nth(1)).to_contain_text("无法读取")
    expect(cards.nth(2)).to_contain_text("100 × 70 → 100 × 70")
    output = cards.nth(2).locator("img").last
    before = output.get_attribute("src")
    page.click("#multiClose")
    page.fill("#field-low", "1")
    page.fill("#field-high", "5")
    expect(page.locator("#download")).to_be_enabled()
    page.click("#multiOpen")
    expect(status).to_contain_text("2 张成功，1 张失败")
    assert output.get_attribute("src") != before

    # Test disappearing main token separately from corrupt local file.
    def missing(route):
        route.fulfill(
            status=404, content_type="application/json", body='{"error":"原图已失效"}'
        )

    page.click("#multiClose")
    page.route("**/api/render", missing)
    page.click("#multiOpen")
    expect(status).to_contain_text("1 张成功，2 张失败")
    expect(cards.first).to_contain_text("原图已失效")
    page.unroute("**/api/render", missing)
    page.set_input_files("#multiFiles", [good] * 4)
    expect(status).to_contain_text("一次最多选择 3 张")
    expect(cards).to_have_count(0)
    page.click("#multiClose")
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.environ.get("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        verify(browser.new_page())
        browser.close()
    print("多图验证通过：文件选择、坏图隔离、参数复验、主图失效隔离及数量上限")
