"""Exercise the storyboard end to end in a real browser with generated local pixels."""

import base64
import json
import os
import shutil

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

URL = os.getenv("LAB_URL", "http://127.0.0.1:8765")


def pixels(url):
    return cv2.imdecode(
        np.frombuffer(base64.b64decode(url.split(",")[1]), np.uint8), -1
    )


def check(page):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(URL)
    expect(page.locator("#download")).to_be_enabled()
    src = np.random.default_rng(7).integers(0, 256, (419, 733, 3), np.uint8)
    page.set_input_files(
        "#file",
        {
            "name": "generated.png",
            "mimeType": "image/png",
            "buffer": cv2.imencode(".png", src)[1].tobytes(),
        },
    )
    expect(page.locator("#name")).to_have_text("generated.png")
    api_calls = []
    page.on("request", lambda r: api_calls.append(r.url) if "/api/" in r.url else None)
    page.evaluate("""() => {
      const old = CanvasRenderingContext2D.prototype.fillText;
      window.sheetLabels = [];
      CanvasRenderingContext2D.prototype.fillText = function(text, ...args) {
        if (!this.canvas.isConnected) window.sheetLabels.push(text);
        return old.call(this, text, ...args);
      };
    }""")
    save = page.locator("#saveStory")
    source_url = page.locator("#before").get_attribute("src")
    specs = page.evaluate(
        "() => Object.fromEntries(ops.map(o => [o.id, Object.fromEntries(o.params.map(p => [p.key,p.default]))]))"
    )

    def step(key, enabled=True, **changes):
        return {"op": key, "enabled": enabled, "params": {**specs[key], **changes}}

    def load(steps):
        with page.expect_response("**/api/recipe"):
            page.set_input_files(
                "#json",
                {
                    "name": "recipe.json",
                    "mimeType": "application/json",
                    "buffer": json.dumps({"version": 1, "steps": steps}).encode(),
                },
            )
        expect(page.locator("#steps button")).to_have_count(len(steps))

    def open_board():
        page.click("#openStory")
        expect(page.locator("#storyboard")).to_be_visible()

    def check_image(item, expected):
        b = pixels(item.get_attribute("src"))
        h, w = expected.shape[:2]
        ratio = min(1, 256 / max(h, w))
        truth = cv2.resize(
            expected,
            (max(1, round(w * ratio)), max(1, round(h * ratio))),
            interpolation=cv2.INTER_AREA,
        )
        assert np.array_equal(b, truth)

    def export(size, labels):
        # Read pixels from the browser's actual downloaded PNG, not a DOM capture.
        before = list(api_calls)
        state = page.evaluate("[recipe(), revision, intermediate, selected]")
        page.evaluate("window.sheetLabels.length = 0")
        with page.expect_download() as event:
            save.click()
        item = event.value
        assert item.suggested_filename == "opencv-storyboard.png"
        png = cv2.imread(str(item.path()), cv2.IMREAD_COLOR)
        assert png is not None and png.shape[:2] == size
        assert page.evaluate("[recipe(), revision, intermediate, selected]") == state
        assert api_calls == before
        drawn = page.evaluate("window.sheetLabels")
        assert all(any(s in text for text in drawn) for s in labels), drawn
        assert all("generated.png" not in text for text in drawn)
        return png

    flow = [step("grayscale"), step("median", False), step("gaussian", k=7, sigma=1.5)]
    load(flow)
    expect(page.locator("#status")).to_have_text("已更新 · 最终结果")
    open_board()
    pictures = page.locator("#storyFrames img")
    expect(pictures).to_have_count(4)
    gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 1.5)
    for i, ref in enumerate([src, gray, gray, blur]):
        check_image(pictures.nth(i), ref)
    cards = page.locator("#storyFrames > *")
    expect(cards.nth(2)).to_contain_text("已禁用")
    png = export(
        (548, 596), ["原图", "1 ·", "2 ·", "3 ·", "已禁用", "733×419", "BGR", "灰度"]
    )
    # Two equal stages (gray, disabled median) in distinct grid positions.
    # Subpixel filtering of the same resized thumbnail at different canvas
    # offsets can differ slightly; unscaled solid pixels below must match exactly.
    delta = cv2.absdiff(png[115:259, 316:572], png[351:495, 24:280])
    assert delta.mean() < 0.15 and delta.max() <= 8
    assert png[135:239, 52:235].std() > 8
    assert not np.array_equal(png[115:259, 24:280], png[115:259, 316:572])
    page.keyboard.press("Escape")
    expect(page.locator("#storyboard")).not_to_be_visible()
    expect(page.locator("#resultTitle")).to_have_text("最终结果")
    assert np.array_equal(pixels(page.locator("#after").get_attribute("src")), blur)
    open_board()
    cards.nth(2).click()
    expect(page.locator("#status")).to_have_text("已更新 · 第 2 步")
    assert np.array_equal(pixels(page.locator("#after").get_attribute("src")), gray)
    assert page.locator("#before").get_attribute("src") == source_url
    assert page.evaluate("recipe().steps") == flow
    print(
        "Real upload, original + 3 exact thumbnails, disabled passthrough, close preserves final and selecting a card shows the correct full-size step."
    )

    # This recipe fails exactly at step two (external reference missing).
    invalid = [step("grayscale"), step("pair_diff"), step("gaussian")]
    load(invalid)
    open_board()
    expect(page.locator("#storyStatus")).to_contain_text("第 2 步")
    expect(pictures).to_have_count(2)
    expect(cards.nth(2)).to_contain_text("此步失败")
    expect(cards.nth(3)).to_contain_text("未执行")
    check_image(pictures.nth(1), gray)
    export((548, 596), ["部分结果 · 第 2 步失败", "此步失败", "未执行"])
    page.click("#closeStory")
    # Hold an already computed real response; even a non-cooperative transport
    # must not repopulate a closed or newly opened board with obsolete frames.
    page.evaluate("""() => {
      const old = window.fetch;
      window.fetch = async (...args) => {
        if (args[0] !== "/api/step-previews") return old(...args);
        window.fetch = old;
        const actual = await old(...args);
        await new Promise(done => {
          window.releaseStory = done;
          document.documentElement.dataset.storyHeld = 'yes';
        });
        return actual;
      };
    }""")
    open_board()
    expect(save).to_be_disabled()
    expect(page.locator("html")).to_have_attribute("data-story-held", "yes")
    page.keyboard.press("Escape")
    load([])
    open_board()
    expect(page.locator("#storyStatus")).to_contain_text("配方为空")
    page.evaluate("window.releaseStory()")
    expect(pictures).to_have_count(1)
    expect(page.locator("#storyStatus")).to_contain_text("配方为空")
    assert page.locator("#before").get_attribute("src") == source_url
    export((312, 304), ["配方为空", "原图", "733×419"])

    # Hold the canvas encoder, then close. Late blobs must not download, even
    # after a fresh board for the same recipe has replaced the first snapshot.
    downloads = []
    page.on("download", lambda d: downloads.append(d))
    page.evaluate("""() => {
      const old = HTMLCanvasElement.prototype.toBlob;
      HTMLCanvasElement.prototype.toBlob = function(callback, ...args) {
        HTMLCanvasElement.prototype.toBlob = old;
        old.call(this, blob => {
          window.releaseBlob = () => callback(blob);
          document.documentElement.dataset.blobHeld = 'yes';
        }, ...args);
      };
    }""")
    save.click()
    expect(page.locator("html")).to_have_attribute("data-blob-held", "yes")
    expect(save).to_be_disabled()
    page.click("#closeStory")
    open_board()
    expect(save).to_be_enabled()
    page.evaluate("window.releaseBlob()")
    expect(save).to_be_enabled()
    page.click("#closeStory")

    # A partial API failure returns a valid partial contact sheet, a total
    # failure never offers an export.
    page.route(
        "**/api/step-previews",
        lambda r: r.fulfill(
            status=503, content_type="application/json", body='{"error":"test failure"}'
        ),
    )
    open_board()
    expect(page.locator("#storyStatus")).to_contain_text("test failure")
    expect(save).to_be_disabled()
    assert not downloads
    page.click("#closeStory")
    page.unroute("**/api/step-previews")

    # Full capacity; final mask adds real alpha (source upload discards it).
    # Check exact ink, 2:1 geometry, checkerboard and neutral letterboxing.
    solid = np.full((128, 256, 3), [15, 87, 189], np.uint8)
    page.set_input_files(
        "#file",
        {
            "name": "generated.png",
            "mimeType": "image/png",
            "buffer": cv2.imencode(".png", solid)[1].tobytes(),
        },
    )
    load(
        [step("median", False) for _ in range(15)]
        + [
            step(
                "paint_mask",
                output="透明抠图",
                marks=[[1, 0, [[5000, 0], [10000, 0], [10000, 10000], [5000, 10000]]]],
            )
        ]
    )
    expect(page.locator("#status")).to_have_text("已更新 · 最终结果")
    open_board()
    png = export((1256, 1180), ["16 ·", "BGRA", "256×128"])
    assert png[120, 28].tolist() == [243, 242, 238]  # letterbox
    assert png[1069, 26].tolist() == [215, 212, 203]  # exposed checker
    assert png[1069, 34].tolist() == [255, 255, 255]
    assert png[1069, 220].tolist() == [15, 87, 189]
    assert np.array_equal(png[115:259, 24:280], png[823:967, 900:1156])
    assert len(downloads) == 1
    assert not errors, errors
    print(
        "Downloaded normal, partial, empty, and full 17-card PNGs: sizes, canvas labels, ink, alpha, API isolation, no stale/error download OK."
    )
    print(
        "Partial failure, downstream skipped, stale late response, empty board, source and recipe isolation: OK"
    )


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        check(browser.new_page(viewport={"width": 1440, "height": 870}))
        browser.close()
