"""Capture authentic README illustrations using only built-in sample images.

Run from the checkout with the browser/test dependencies installed:
    CHROMIUM_PATH=/path/to/chromium python -m tools.capture_readme --output readme-screens
Existing image files are never overwritten.
"""

import argparse
import io
import json
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from tools.browser_suite import browser_path, local_server

NAMES = ("dct-workbench.webp", "step-input-export.webp")


def save_webp(page, path):
    data = page.screenshot(type="png", animations="disabled")
    with Image.open(io.BytesIO(data)) as screenshot, path.open("xb") as stream:
        screenshot.convert("RGB").save(stream, format="WEBP", lossless=True, method=6)


def capture(page, url, folder):
    expect.set_options(timeout=20000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url + "/?demo=dct_restore")
    expect(page.locator("#metricTitle")).to_have_text("分块 DCT 重建 · 8×8")
    page.locator("#field-keep_x").fill("2")
    page.locator("#field-keep_y").fill("4")
    expect(page.locator("#dctEnergyGrid")).to_have_attribute(
        "aria-label", "DCT 能量矩阵，横轴 u、纵轴 v，保留 2×4 个频率位置"
    )
    expect(page.locator("#download")).to_be_enabled()
    page.locator("#search").fill("DCT")
    page.locator("#panel").evaluate("el => el.scrollTop = 0")
    for image in ("#before", "#after"):
        page.locator(image).evaluate("(el) => el.decode()")
    page.evaluate("document.fonts.ready")
    save_webp(page, folder / NAMES[0])

    # Use the same built-in sample but really run a two-step recipe. Selecting
    # the second step then requests its actual grayscale input, not a mockup.
    page.set_viewport_size(dict(width=1600, height=1050))
    steps = [
        dict(op="grayscale", enabled=True, params={}),
        dict(op="dct_restore", enabled=True, params=dict(keep_x=2, keep_y=4)),
    ]
    page.locator("#json").set_input_files(
        {
            "name": "readme-demo.json",
            "mimeType": "application/json",
            "buffer": json.dumps(dict(version=1, steps=steps)).encode(),
        }
    )
    expect(page.locator("#steps button")).to_have_count(2)
    expect(page.locator("#metricTitle")).to_have_text("分块 DCT 重建 · 8×8")
    expect(page.locator("#exportStep")).to_be_enabled()
    page.locator("#exportStep").click()
    expect(page.locator("#stepInfo")).to_contain_text("第 1 步输出")
    expect(page.locator("#stepPython")).to_be_visible()
    expect(page.locator("#stepCommand")).to_have_text(
        "python lab.py input.png result.png"
    )
    save_webp(page, folder / NAMES[1])
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=True)
    if any((folder / n).exists() for n in NAMES):
        raise FileExistsError("请选空输出目录或移走旧截图；不会覆盖已有文件")
    with local_server() as url, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=browser_path(), args=["--no-sandbox"]
        )
        page = browser.new_page(
            viewport=dict(width=1600, height=1280), device_scale_factor=1
        )
        page.set_default_timeout(20000)
        capture(page, url, folder)
        browser.close()
    print("Captured:", *(folder / n for n in NAMES))


if __name__ == "__main__":
    main()
