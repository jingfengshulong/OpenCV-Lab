"""Native-coordinate main image probe; stale value regression on keyboard edits."""

import base64
import os

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(page):
    errors, requests = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda req: requests.append(req.url))
    page.goto(os.environ["LAB_URL"])
    expect(page.locator("#download")).to_be_enabled()
    y, x = np.indices((37, 83))
    a = np.uint8(np.stack((x + y, 2 * x + y, x + 3 * y), axis=-1))
    raw = a.astype(np.uint16) * 257
    page.locator("#file").set_input_files(
        dict(
            name="source16.png",
            mimeType="image/png",
            buffer=cv2.imencode(".png", raw)[1].tobytes(),
        )
    )
    expect(page.locator("#name")).to_have_text("source16.png")
    expect(page.locator("#inMeta")).to_contain_text("16 位按 1/257")
    page.locator("#search").fill("contrast")
    page.locator('[data-library-focus="choose:contrast"]').click()
    page.locator("#field-gain").fill("1")
    page.locator("#field-offset").fill("0")
    expect(page.locator("#download")).to_be_enabled()

    def hover(image, x, y, expected):
        box = page.locator(image).bounding_box()
        h, w = expected.shape[:2]
        page.mouse.move(
            box["x"] + (x + 0.5) * box["width"] / w,
            box["y"] + (y + 0.5) * box["height"] / h,
        )
        r, g, b = expected[y, x][::-1]
        gray = cv2.cvtColor(expected, cv2.COLOR_BGR2GRAY)[y, x]
        expect(page.locator("#pixel")).to_contain_text(
            f"({x}, {y}) RGB {r}, {g}, {b} · 灰度 {gray}"
        )
        expect(page.locator("#pixel")).to_contain_text("uint8 处理值")

    page.locator("#field-offset").focus()
    hover("#after", 23, 11, a)
    old = page.locator("#pixel").inner_text()
    # Keep the new real render in flight; the old value must be invalidated
    # immediately (not just when the response finally completes).
    held = []

    def delay(route):
        p = route.request.post_data_json["recipe"]["steps"][0]["params"]
        if p["offset"] == 40:
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/render", delay)
    with page.expect_request(
        lambda req: (
            req.url.endswith("/api/render")
            and req.post_data_json["recipe"]["steps"][0]["params"]["offset"] == 40
        )
    ):
        page.keyboard.press("Control+A")
        page.keyboard.type("40")
    expect(page.locator("#download")).to_be_disabled()
    expect(page.locator("#pixel")).to_have_text("处理图 uint8 · 悬停查看像素")
    assert len(held) == 1
    held.pop().continue_()
    page.unroute("**/api/render", delay)
    expect(page.locator("#download")).to_be_enabled()
    changed = cv2.addWeighted(a, 1, a, 0, 40)
    data = page.locator("#after").get_attribute("src")
    actual = cv2.imdecode(
        np.frombuffer(base64.b64decode(data.split(",")[1]), np.uint8), -1
    )
    np.testing.assert_array_equal(actual, changed)
    current = page.locator("#pixel").inner_text()
    print("Before keyboard edit:", old, "; after genuine changed PNG:", current)
    assert "RGB" not in current, (
        "stale readout persisted after actual result pixels changed"
    )
    # Read both the changed frame and original processing image, including
    # non-square last pixels and fit→native zoom via keyboard.
    count = len(requests)
    hover("#after", 24, 11, changed)
    hover("#after", 23, 11, changed)
    page.locator("#percent").focus()
    page.keyboard.press("Enter")
    expect(page.locator("#pixel")).to_have_text("处理图 uint8 · 悬停查看像素")
    hover("#after", 82, 36, changed)
    hover("#before", 0, 0, a)
    hover("#before", 82, 36, a)
    page.locator("#fit").focus()
    page.keyboard.press("Enter")
    expect(page.locator("#pixel")).to_have_text("处理图 uint8 · 悬停查看像素")
    hover("#before", 23, 11, a)
    assert not [u for u in requests[count:] if "/api/" in u]

    other = np.full(a.shape, [17, 29, 51], np.uint8)
    page.locator("#file").set_input_files(
        dict(
            name="fresh.png",
            mimeType="image/png",
            buffer=cv2.imencode(".png", other)[1].tobytes(),
        )
    )
    expect(page.locator("#name")).to_have_text("fresh.png")
    expect(page.locator("#download")).to_be_enabled()
    expect(page.locator("#pixel")).to_have_text("处理图 uint8 · 悬停查看像素")
    hover("#before", 24, 11, other)
    hover("#after", 24, 11, cv2.addWeighted(other, 1, other, 0, 40))
    assert not errors, errors
    print(
        "Fresh pointer readout correct: native last pixels, zoom invalidation, image replacement and local processing values."
    )


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ["CHROMIUM_PATH"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(20000)
        expect.set_options(timeout=20000)
        verify(page)
        browser.close()
