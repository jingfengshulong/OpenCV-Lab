"""在运行中的实验台验证本步输入取色（包括缩放、取消、撤销和过期响应）。"""

import math
import os
import shutil

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(page):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(os.environ.get("LAB_URL", "http://127.0.0.1:8765") + "/?demo=lab_key")
    lab = page.locator("#pickLab")
    expect(lab).to_be_visible()
    image = page.locator("#pickStage img")
    readout = page.locator("#pickReadout")
    dialog = page.locator("#colorPicker")
    fields = [page.locator("#field-" + c) for c in ("red", "green", "blue", "delta")]

    def params():
        return tuple(int(field.input_value()) for field in fields)

    def open_picker():
        lab.click()
        expect(image).to_be_focused()

    def upload(frame, name):
        page.locator("#file").set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", frame)[1].tobytes(),
            )
        )
        expect(page.locator("#name")).to_have_text(name)
        expect(page.locator("#download")).to_be_enabled()

    def click_pixel(x, y):
        # Browser zoom and CSS fitting alter bounds, not the sampled pixel.
        rect = image.bounding_box()
        assert rect
        cx = math.ceil(rect["x"] + x * rect["width"] / w)
        cy = math.ceil(rect["y"] + y * rect["height"] / h)
        page.mouse.click(cx, cy)

    # Non-square, larger than the dialog; distinctive RGB values with different neighbours.
    h, w = 200, 1080
    row, col = np.indices((h, w))
    rgb = np.stack([col % 101, row % 251, (row + col) % 241], axis=-1).astype(np.uint8)
    upload(rgb[:, :, ::-1], "ramp.png")
    fields[-1].fill("3")
    before = params()
    open_picker()
    rect = image.bounding_box()
    assert rect and rect["width"] < w
    # Hit a reachable pixel even where a CSS pixel covers multiple input pixels.
    x = int((math.floor(rect["x"] + 265) - rect["x"]) * w / rect["width"])
    y = int((math.floor(rect["y"] + 70) - rect["y"]) * h / rect["height"])
    at = tuple(map(int, rgb[y, x]))
    click_pixel(x, y)
    expect(readout).to_have_text(f"({x}, {y}) · RGB " + ", ".join(map(str, at)))
    expect(page.locator("#pickMarker")).to_be_visible()
    page.keyboard.press("Escape")
    expect(lab).to_be_focused()
    assert params() == before
    open_picker()
    page.locator("#pickScale").click()
    assert image.bounding_box()["width"] == w
    click_pixel(x - 1, y)
    image.press("ArrowRight")
    expect(readout).to_have_text(f"({x}, {y}) · RGB " + ", ".join(map(str, at)))
    page.locator("#pickApply").click()
    expect(lab).to_be_focused()
    assert params() == (*at, 3)
    page.locator("#undo").click()
    assert params() == before
    page.locator("#redo").click()
    assert params() == (*at, 3)

    # Replace first step with invert and append Lab through the public library.
    page.locator("#search").fill("invert")
    page.locator('[data-library-focus="choose:invert"]').click()
    page.locator("#search").fill("lab_key")
    page.get_by_role("button", name="追加 Lab 色距选区").click()
    fields[-1].fill("0")
    expect(page.locator("#download")).to_be_enabled()
    before = params()
    open_picker()
    click_pixel(x, y)
    inverted = tuple(255 - v for v in at)
    expect(readout).to_have_text(f"({x}, {y}) · RGB " + ", ".join(map(str, inverted)))
    page.locator("#pickCancel").click()
    assert params() == before

    # A failed prefix must not fall back to the original image or change RGB.
    page.route(
        "**/api/render",
        lambda route: route.fulfill(status=400, json={"error": "前一步不可用"}),
    )
    lab.click()
    expect(readout).to_contain_text("前一步不可用")
    expect(page.locator("#pickApply")).to_be_disabled()
    page.locator("#pickCancel").click()
    page.unroute("**/api/render")
    assert params() == before

    # A source replacement during fetch closes the old dialog and invalidates its response.
    held = []

    def hold_prefix(route):
        if len(route.request.post_data_json["recipe"]["steps"]) == 1:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/render", hold_prefix)
    with page.expect_request(lambda req: req.url.endswith("/api/render")):
        lab.click()
    expect(readout).to_contain_text("正在读取")
    # set_input_files emulates an async upload resolving while the modal is open.
    newer = np.full_like(rgb, [11, 121, 219])
    upload(newer[:, :, ::-1], "replacement.png")
    expect(dialog).not_to_be_visible()
    assert held
    with page.expect_response(lambda res: res.url.endswith("/api/render")):
        held[0].fulfill(status=400, json={"error": "已过期的响应"})
    page.unroute("**/api/render")
    assert params() == before
    open_picker()
    click_pixel(x, y)
    expect(readout).to_contain_text("RGB 244, 134, 36")
    page.locator("#pickApply").click()
    assert params() == (244, 134, 36, 0)
    expect(page.locator("#download")).to_be_enabled()
    # The actual mask for a uniform input must be fully selected at ΔE=0.
    with page.expect_download() as event:
        page.locator("#download").click()
    mask = cv2.imread(str(event.value.path()), cv2.IMREAD_UNCHANGED)
    assert mask.shape == (h, w) and np.all(mask == 255)
    assert not errors, errors
    print(
        "Lab 取色：缩放坐标、逐像素移动、取消、三通道单次撤销、前序反色、错误与过期响应、全白掩码均通过"
    )


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1100, "height": 800})
        page.set_default_timeout(15000)
        verify(page)
        browser.close()
