"""先启动 app.py，再用 Chromium 检查形态学网格、配方和导出。"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

URL = "http://127.0.0.1:8765/"


def check(page, folder):
    page.set_default_timeout(15000)
    errors, urls = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda req: urls.append(req.url))

    def ready():
        expect(page.locator("#download")).to_be_enabled()
        expect(page.locator("#notice")).to_be_hidden()

    def save(button, name):
        with page.expect_download() as download:
            page.click("#" + button)
        download.value.save_as(folder / name)

    def load(button, name):
        with page.expect_file_chooser() as chooser:
            page.click("#" + button)
        with page.expect_response("**/api/render"):
            chooser.value.set_files(folder / name)
        ready()

    def output(name):
        save("download", name)
        return cv2.imdecode(np.frombuffer((folder / name).read_bytes(), np.uint8), -1)

    # 在注册表尚未返回时输入搜索词。
    held = []
    page.route("**/api/init", lambda route: held.append(route))
    with page.expect_request("**/api/init"):
        page.goto(URL, wait_until="domcontentloaded")
    page.fill("#search", "自定义形态学核")
    held[0].continue_()
    page.locator("#library button").first.click()
    expect(page.locator("#title")).to_have_text("形态学运算")
    ready()
    cells = page.locator(".elementGrid button")
    selected = page.locator('.elementGrid [aria-pressed="true"]')
    expect(cells).to_have_count(25)
    expect(selected).to_have_count(17)

    a = np.zeros((90, 160), np.uint8)
    a[10, 35:65] = 255
    a[40:80, 98] = 255
    (folder / "方向.png").write_bytes(cv2.imencode(".png", a)[1].tobytes())
    load("upload", "方向.png")
    page.select_option("#field-mode", "开运算")
    page.select_option("#field-shape", "水平线")
    ready()
    expect(selected).to_have_count(5)
    horizontal = output("水平.png")
    assert horizontal[10].sum() == 30 * 255 and not horizontal[40:].any()
    page.fill("#field-k", "4")
    expect(page.locator("#download")).to_be_disabled()
    expect(page.locator(".elementPanel")).to_be_hidden()
    page.fill("#field-k", "3")
    page.select_option("#field-mode", "膨胀")
    page.fill("#field-n", "2")
    ready()
    expect(cells).to_have_count(9)
    page.get_by_role("button", name="放大编辑").click()
    dialog = page.locator(".elementPanel dialog")
    expect(dialog).to_be_visible()
    page.get_by_role("button", name="仅中心").click()
    expect(cells.nth(4)).to_be_disabled()
    cells.nth(5).click()
    cells.nth(4).click()
    expect(selected).to_have_count(1)
    expect(cells.nth(5)).to_be_disabled()
    page.get_by_role("button", name="顺时针转 90°").click()
    expect(cells.nth(7)).to_be_disabled()
    page.get_by_role("button", name="完成").click()
    expect(dialog).to_be_hidden()
    ready()
    expect(page.locator("#field-k")).to_be_disabled()
    page.click("#undo")
    expect(cells.nth(5)).to_be_disabled()
    ready()
    expected = np.roll(a, -2, axis=1)
    assert np.array_equal(output("预览.png"), expected)
    save("save", "配方.json")
    recipe = json.loads((folder / "配方.json").read_text(encoding="utf-8"))
    assert recipe["steps"][0]["params"]["shape"] == ["000", "001", "000"]
    page.click("#reset")
    expect(page.locator("#field-k")).to_be_enabled()
    load("load", "配方.json")
    assert np.array_equal(output("重载.png"), expected)
    page.click("#python")
    save("savePy", "lab.py")
    page.click("#close")
    subprocess.run(
        [sys.executable, "-I", "lab.py", "方向.png", "独立.png"], cwd=folder, check=True
    )
    assert (folder / "独立.png").read_bytes() == (folder / "预览.png").read_bytes()
    page.select_option("#field-shape", "菱形")
    expect(page.locator("#field-k")).to_be_enabled()
    page.fill("#field-k", "21")
    ready()
    expect(cells).to_have_count(441)
    expect(selected).to_have_count(221)
    for width, height in [(1024, 768), (390, 844)]:
        page.set_viewport_size(dict(width=width, height=height))
        page.get_by_role("button", name="放大编辑").click()
        assert dialog.evaluate("el => el.scrollWidth <= el.clientWidth+1")
        page.keyboard.press("Escape")
        expect(dialog).to_be_hidden()
        expect(page.locator(".elementPanel > div .elementGrid")).to_be_visible()
    assert not errors, errors
    assert all(url.startswith((URL, "data:", "blob:")) for url in urls)
    print(
        "初始化搜索、方向开运算、无效尺寸、放大点选、旋转与撤销、重载、独立脚本 PNG 字节一致、最大网格及双视口通过"
    )


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as path:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        print("Chromium", browser.version)
        check(browser.new_page(viewport=dict(width=1440, height=930)), Path(path))
        browser.close()
