"""Recover a tab after genuine server eviction; use only generated image fixtures."""

import base64
import os
import shutil

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def run(browser, base, *, tiff=False):
    context = browser.new_context()
    page, churn = context.new_page(), context.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    for tab in (page, churn):
        tab.goto(base)
        expect(tab.locator("#download")).to_be_enabled()
    rng = np.random.default_rng(705)
    pixels = rng.integers(0, 256, (48, 80), dtype=np.uint8)
    ext = ".tif" if tiff else ".png"
    buf = cv2.imencode(ext, pixels.astype(np.uint16) * 257 if tiff else pixels)[
        1
    ].tobytes()
    file = {
        "name": "原图" + ext,
        "mimeType": "image/tiff" if tiff else "image/png",
        "buffer": buf,
    }
    ready = page.locator("#download")
    page.locator("#file").set_input_files(file)
    expect(page.locator("#name")).to_have_text(file["name"])
    page.locator("#field-low").fill("91")
    expect(ready).to_be_enabled()
    expected = page.locator("#after").get_attribute("src")
    decoded = cv2.imdecode(
        np.frombuffer(base64.b64decode(expected.split(",")[1]), np.uint8), 0
    )
    assert decoded.shape == pixels.shape and 0 < np.count_nonzero(decoded) < pixels.size
    checkpoint = "() => JSON.parse(sessionStorage.getItem('cv-lab-edit-11'))"
    saved = page.evaluate(checkpoint)
    metadata = page.locator("#inMeta").text_content()
    assert ("uint16 · 1 通道 · TIFF" if tiff else "uint8 · 1 通道 · PNG") in metadata
    for i in range(4):
        name = f"other-{i}{ext}"
        churn.locator("#file").set_input_files({**file, "name": name})
        expect(churn.locator("#name")).to_have_text(name)
        expect(churn.locator("#download")).to_be_enabled()
    page.reload()
    expect(ready).to_be_enabled()
    page.route(
        "**/api/recall",
        lambda route: route.fulfill(
            status=503, content_type="application/json", body='{"error":"offline"}'
        ),
        times=1,
    )
    page.locator("#resume").click()
    expect(page.locator("#notice")).to_contain_text("offline")
    expect(page.locator("#resume")).to_have_text("恢复编辑")
    page.locator("#resume").click()
    expect(page.locator("#notice")).to_contain_text("失效")

    if os.getenv("LAB_EXPECT_OLD_BUG") == "1":
        page.locator("#file").set_input_files(file)
        expect(page.locator("#name")).to_have_text(file["name"])
        expect(ready).to_be_enabled()
        assert page.evaluate(checkpoint)["recipe"] != saved["recipe"]
        print(
            "Baseline: eviction + normal re-upload overwrites saved recipe with default."
        )
        context.close()
        return

    recover = page.get_by_role("button", name="重选原图并恢复")
    expect(recover).to_be_visible()
    with page.expect_file_chooser() as chooser:
        recover.click()
    chooser.value.set_files({**file, "buffer": b"not an image"})
    expect(page.locator("#notice")).to_contain_text("当前工作区未改动")
    expect(recover).to_be_enabled()
    assert page.evaluate(checkpoint) == saved
    with page.expect_file_chooser() as chooser:
        recover.click()
    chooser.value.set_files({**file, "name": "原图副本" + ext})
    expect(page.locator("#name")).to_have_text("原图副本" + ext)
    expect(page.locator("#field-low")).to_have_value("91")
    expect(ready).to_be_enabled()
    expect(recover).to_be_hidden()
    assert page.locator("#after").get_attribute("src") == expected
    with page.expect_download() as downloaded:
        ready.click()
    assert downloaded.value.path().read_bytes() == base64.b64decode(
        expected.split(",")[1]
    )
    restored = page.evaluate(checkpoint)
    assert restored["recipe"] == saved["recipe"] and restored["token"] != saved["token"]
    expect(page.locator("#inMeta")).to_have_text(metadata)
    page.reload()
    page.locator("#resume").click()
    expect(page.locator("#field-low")).to_have_value("91")
    expect(ready).to_be_enabled()
    assert page.locator("#after").get_attribute("src") == expected
    expect(page.locator("#inMeta")).to_have_text(metadata)
    assert not errors, errors
    print(
        "Two tabs: 503 retry, real source eviction, invalid file retry, unchanged recipe, exact preview/download and second reload."
    )
    context.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        run(
            browser,
            (
                os.getenv("LAB_BASE_URL")
                or os.getenv("LAB_URL")
                or "http://127.0.0.1:8765/"
            ),
        )
        browser.close()
