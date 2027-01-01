"""Exercise the saved-snapshot PNG workflow against the real UI/API in Chromium."""

import json
import os
import shutil

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def check(page):
    errors, requests, downloads = [], [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url) if "/api/" in r.url else None)
    page.on("download", lambda d: downloads.append(d.suggested_filename))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    save = page.locator("#saveComparison")
    ready = page.locator("#download")
    expect(ready).to_be_enabled()
    source = np.full((128, 256, 3), [15, 87, 189], np.uint8)
    source[:, 128:] = [125, 210, 80]
    page.set_input_files(
        "#file",
        dict(
            name="private-photo.png",
            mimeType="image/png",
            buffer=cv2.imencode(".png", source)[1].tobytes(),
        ),
    )
    expect(page.locator("#name")).to_have_text("private-photo.png")
    expect(ready).to_be_enabled()
    specs = page.evaluate("""Object.fromEntries(ops.map(o => [o.id,
       Object.fromEntries(o.params.map(p => [p.key,p.default]))]))""")

    def step(op, **params):
        return dict(op=op, params={**specs[op], **params}, enabled=True)

    def load(*steps, failed=False):
        with page.expect_response("**/api/render"):
            page.set_input_files(
                "#json",
                dict(
                    name="private-recipe.json",
                    mimeType="application/json",
                    buffer=json.dumps(dict(version=1, steps=steps)).encode(),
                ),
            )
        if failed:
            expect(ready).to_be_disabled()
        else:
            expect(ready).to_be_enabled()

    load(step("gaussian", k=7), step("otsu"))
    page.locator("#steps button").first.click()
    page.click("#intermediate")
    expect(ready).to_be_enabled()
    page.click("#pin")
    expect(page.locator("#board")).to_have_text("对照 1")
    page.click("#final")
    expect(ready).to_be_enabled()
    page.click("#scan")
    expect(save).to_be_hidden()
    page.fill("#values", "3,7,11")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("已完成")
    page.select_option("#scanMetric", label="第 2 步 · otsu · threshold")
    page.locator(".trial .keepTrial").first.click()
    page.click("#exitBoard")
    load(
        step(
            "paint_mask",
            output="透明抠图",
            marks=[[1, 0, [[5000, 0], [10000, 0], [10000, 10000], [5000, 10000]]]],
        )
    )
    page.click("#board")
    expect(save).to_be_enabled()
    page.evaluate("""() => {
      const draw = CanvasRenderingContext2D.prototype.fillText;
      window.labels = [];
      CanvasRenderingContext2D.prototype.fillText = function(label, ...rest) {
        window.labels.push(label); return draw.call(this,label,...rest);
      };
    }""")
    state_js = "[revision,recipe(),selected,intermediate,$('variants').innerHTML]"
    before, state = list(requests), page.evaluate(state_js)
    with page.expect_download() as event:
        save.click()
    assert event.value.suggested_filename == "opencv-comparison.png"
    png = cv2.imread(str(event.value.path()), cv2.IMREAD_COLOR)
    assert png.shape == (598, 596, 3)
    # No resize at 256x128. Rows are [source, gaussian] and [scan, alpha].
    assert png[145, 74].tolist() == [15, 87, 189]
    assert png[145, 365].tolist() == [15, 87, 189]
    assert png[406, 74].tolist() == [0, 0, 0]
    assert png[406, 226].tolist() == [255, 255, 255]
    assert png[386, 318].tolist() == [215, 212, 203]
    assert png[386, 326].tolist() == [255, 255, 255]
    assert png[406, 522].tolist() == [125, 210, 80]
    labels = " / ".join(page.evaluate("window.labels"))
    for item in (
        "原图",
        "快照 1",
        "快照 2",
        "当前配置",
        "最终结果",
        "第 1 步",
        "256×128",
        "BGRA",
        "k=7",
        "threshold",
    ):
        assert item in labels, labels
    assert "private-" not in labels and "10000" not in labels
    assert before == requests and state == page.evaluate(state_js)

    # Close/reopen before encoding resolves. No late download on the new board.
    page.evaluate("""() => {
      const old = HTMLCanvasElement.prototype.toBlob;
      HTMLCanvasElement.prototype.toBlob = function(cb,...args) {
        HTMLCanvasElement.prototype.toBlob = old;
        old.call(this, blob => { window.release = () => cb(blob); }, ...args);
      };
    }""")
    save.click()
    page.wait_for_function("!!window.release")
    page.click("#exitBoard")
    page.click("#board")
    page.evaluate("window.release()")
    expect(save).to_be_enabled()
    assert len(downloads) == 1
    # Broken displayed image: never silently omit or include a placeholder.
    page.locator(".stored img").first.evaluate(
        "img => { img.src='data:image/png,broken'; }"
    )
    expect(save).to_be_disabled()
    page.click("#exitBoard")
    load(step("grayscale"), step("pair_diff"), failed=True)
    page.locator("#steps button").first.click()
    page.click("#intermediate")
    expect(ready).to_be_enabled()
    expect(page.locator("#notice")).to_be_visible()
    page.click("#board")
    expect(save).to_be_disabled()
    page.click("#exitBoard")
    load(step("pair_diff"), failed=True)
    page.click("#board")
    expect(save).to_be_disabled()
    assert not errors, errors
    print(
        "Snapshot A/B PNG: real intermediate, saved scan metric, alpha, private labels, pixel checks, failed/stale guards and zero reprocessing OK."
    )


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        )
        check(browser.new_page(viewport={"width": 1440, "height": 900}))
        browser.close()
