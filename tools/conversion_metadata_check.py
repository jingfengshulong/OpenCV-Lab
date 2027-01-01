"""Real Chromium types panel: output metadata agrees with the actual PNG."""

import base64
import os

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def image_from_preview(page):
    raw = page.locator("#after").get_attribute("src").split(",", 1)[1]
    return cv2.imdecode(
        np.frombuffer(base64.b64decode(raw), np.uint8), cv2.IMREAD_UNCHANGED
    )


def verify(page):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    url = os.environ["LAB_URL"] + "/?demo="
    notes = {
        "hog_cells": "灰度方向图",
        "hog_compare": "灰度绝对差",
        "lbp_compare": "二值编码不一致图",
        "ssim_map": "灰度局部 SSIM 图",
    }
    types = page.locator("#types")
    for op, note in notes.items():
        page.goto(url + op)
        expect(types.locator("span")).to_contain_text(note)
        expect(types.locator("span")).not_to_contain_text("BGR 标记图")
        out = image_from_preview(page)
        assert out.ndim == 2, (op, out.shape)
        h, w = out.shape[:2]
        expect(types.locator("strong")).to_contain_text(f"→ {w} × {h} 灰度")
        print(f"{op}: one-channel PNG {w}x{h}; {note}")

    page.goto(url + "histogram_match")
    expect(types.locator("span")).to_contain_text("输入灰度")
    y, x = np.indices((24, 31))
    a = np.uint8(np.stack((x + 10, y + 30, x * 4 + y), axis=-1))
    page.locator("#file").set_input_files(
        dict(
            name="color.png",
            mimeType="image/png",
            buffer=cv2.imencode(".png", a)[1].tobytes(),
        )
    )
    expect(page.locator("#name")).to_have_text("color.png")
    expect(types.locator("span")).to_contain_text("YCrCb")
    expect(types.locator("strong")).to_contain_text("31 × 24 BGR → 31 × 24 BGR")
    assert image_from_preview(page).shape == (24, 31, 3)
    page.locator("#field-mode").select_option("灰度")
    expect(types.locator("span")).to_contain_text("输出灰度")
    expect(types.locator("strong")).to_contain_text("31 × 24 BGR → 31 × 24 灰度")
    assert image_from_preview(page).shape == (24, 31)
    assert not errors, errors
    print("histogram_match: preserve-color and gray mode panel/PNG match")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ["CHROMIUM_PATH"])
        page = browser.new_page()
        page.set_default_timeout(20000)
        expect.set_options(timeout=20000)
        verify(page)
        browser.close()
