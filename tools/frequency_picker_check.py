"""Check the real step-input spectrum, wrapped conjugate bins and exported replay."""

import base64
import json
import math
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
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=notch_reject")
    expect(page.locator("#name")).to_contain_text("周期条纹标板")
    button, image, read, apply = (
        page.locator(s)
        for s in ("#pickFrequency", "#freqStage img", "#freqReadout", "#freqApply")
    )

    def open_picker():
        button.click()
        expect(image).to_be_focused()

    def fields():
        return [
            int(page.locator("#field-" + k).input_value())
            for k in ("kx", "ky", "radius", "strength")
        ]

    def upload(a, name):
        page.locator("#file").set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", a)[1].tobytes(),
            )
        )
        expect(page.locator("#name")).to_have_text(name)
        expect(page.locator("#download")).to_be_enabled()

    def click(x, y):
        # Actual mouse coordinates at the bin center in the fitted image.
        box = image.bounding_box()
        assert box
        page.mouse.click(
            math.ceil(box["x"] + x * box["width"] / w),
            math.ceil(box["y"] + y * box["height"] / h),
        )

    def decode():
        png = base64.b64decode(image.get_attribute("src").split(",", 1)[1])
        return cv2.imdecode(np.frombuffer(png, np.uint8), 0)

    # Demo: click the negative-frequency member of the known stripe pair.
    w, h = 320, 224
    open_picker()
    click(w // 2 - 24, h // 2)
    expect(read).to_have_text("水平 kx = 24，垂直 ky = 0")
    assert decode()[h // 2, w // 2 - 24] >= 245
    expect(page.locator(".frequency-marker.paired")).to_be_visible()
    # DC is always preserved. At even-axis Nyquist the two markers coincide.
    click(w // 2, h // 2)
    expect(read).to_contain_text("直流")
    expect(apply).to_be_disabled()
    click(0, 0)
    expect(read).to_have_text("水平 kx = 160，垂直 ky = 112")
    expect(page.locator(".frequency-marker.paired")).to_be_hidden()
    page.keyboard.press("Escape")
    expect(button).to_be_focused()
    assert fields()[:2] == [24, 0]

    # Odd dimensions and a slanted harmonic. A horizontal flip upstream
    # swaps the sign of ky in the equivalent positive-kx representation.
    w, h = 1025, 129
    col, row = np.meshgrid(np.arange(w), np.arange(h))
    a = np.rint(122 + 80 * np.cos(2 * np.pi * (41 * col / w + 7 * row / h))).astype(
        np.uint8
    )
    upload(a, "diagonal.png")
    page.locator("#search").fill("flip")
    page.locator("#library div > button").first.click()
    page.locator("#search").fill("notch_reject")
    page.get_by_role("button", name="追加 周期条纹陷波").click()
    page.locator("#field-radius").fill("0")
    page.locator("#field-strength").fill("75")
    expect(page.locator("#download")).to_be_enabled()
    baseline = fields()
    open_picker()
    spectrum = decode()
    assert spectrum.shape == (h, w)
    cx, cy = w // 2, h // 2
    assert spectrum[cy + 7, cx - 41] >= 254 and spectrum[cy - 7, cx + 41] >= 254
    assert int(spectrum[cy + 7, cx + 41]) + 50 < int(spectrum[cy + 7, cx - 41]), (
        spectrum[cy + 7, cx + 41]
    )
    rect = image.bounding_box()
    assert rect and rect["width"] < w
    # A CSS pixel may span multiple bins. Verify mapping at an integer pointer
    # location where the sampled bin does not depend on fractional event rounding.
    sx, sy = math.ceil(rect["x"] + 60), math.ceil(rect["y"] + 20)
    x = math.floor((sx - rect["x"]) * w / rect["width"])
    y = math.floor((sy - rect["y"]) * h / rect["height"])
    page.mouse.click(sx, sy)
    expect(read).to_have_text(f"水平 kx = {cx - x}，垂直 ky = {cy - y}")
    page.locator("#freqScale").click()
    assert image.bounding_box()["width"] == w
    click(cx - 40, cy + 7)
    image.press("ArrowLeft")
    expect(read).to_have_text("水平 kx = 41，垂直 ky = -7")
    # Conjugate ring is centered on the actual mirror peak.
    mark = page.locator(".frequency-marker.paired").bounding_box()
    rect = image.bounding_box()
    assert mark and abs(mark["x"] + mark["width"] / 2 - rect["x"] - (cx + 41 + 0.5)) < 1
    assert abs(mark["y"] + mark["height"] / 2 - rect["y"] - (cy - 7 + 0.5)) < 1
    apply.click()
    assert fields() == [41, -7, 0, 75]
    page.locator("#undo").click()
    assert fields() == baseline
    page.locator("#redo").click()
    assert fields() == [41, -7, 0, 75]
    expect(page.locator("#metricGrid")).to_contain_text("41, -7")

    def download(selector, name):
        with page.expect_download() as event:
            page.locator(selector).click()
        event.value.save_as(folder / name)

    download("#source", "input.png")
    download("#download", "visible.png")
    download("#saveReport", "web.json")
    page.locator("#python").click()
    download("#savePy", "lab.py")
    page.keyboard.press("Escape")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "lab.py",
            "input.png",
            "out.png",
            "--report",
            "out.json",
        ],
        cwd=folder,
        check=True,
        timeout=60,
    )
    assert (folder / "out.png").read_bytes() == (folder / "visible.png").read_bytes()
    report = json.loads((folder / "web.json").read_text())
    assert report == json.loads((folder / "out.json").read_text())
    assert report["2"]["center_bins"] == [41, -7]

    # Failed probe cannot accidentally sample the source. Nor can an obsolete
    # async probe apply to a new input after it has replaced the source.
    page.route(
        "**/api/render", lambda r: r.fulfill(status=400, json={"error": "前序处理失败"})
    )
    button.click()
    expect(read).to_contain_text("前序处理失败")
    expect(apply).to_be_disabled()
    page.locator("#freqCancel").click()
    page.unroute("**/api/render")
    held = []

    def hold(route):
        if route.request.post_data_json["recipe"]["steps"][-1]["op"] == "spectrum":
            held.append(route)
        else:
            route.continue_()

    page.route("**/api/render", hold)
    with page.expect_request(lambda r: r.url.endswith("/api/render")):
        button.click()
    expect(read).to_contain_text("正在计算")
    upload(np.full((33, 51), 172, np.uint8), "replacement.png")
    expect(page.locator("#frequencyPicker")).to_be_hidden()
    assert held
    held[0].fulfill(status=400, json={"error": "过期响应"})
    page.unroute("**/api/render")
    open_picker()
    expect(read).to_contain_text("51 × 33")
    expect(apply).to_be_disabled()
    page.locator("#freqCancel").click()
    assert fields() == [41, -7, 0, 75]
    assert not errors, errors
    print(
        "Frequency picker: known peaks, flip prefix, fit/1:1, DC/Nyquist, keyboard, cancel/undo, replay, stale/error: OK"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1100, "height": 800})
        page.set_default_timeout(10000)
        verify(page, Path(temp))
        browser.close()
