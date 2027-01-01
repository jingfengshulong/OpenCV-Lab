"""Live controls, measured output, recipe and standalone tone-curve reproducibility."""

import json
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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=tone_curve")
    expect(page.locator("#title")).to_have_text("五点色调曲线")
    a = np.random.default_rng(4).integers(0, 256, (103, 81, 3), np.uint8)
    a[:, 40:] //= 3
    (folder / "input.png").write_bytes(cv2.imencode(".png", a)[1].tobytes())
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#steps small").first).to_contain_text("81×103")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        path = folder / name
        event.value.save_as(path)
        return path

    def updated(control, action, value):
        old = page.locator("#after").get_attribute("src")
        getattr(page.locator(control), action)(value)
        page.wait_for_function(
            "old => document.querySelector('#after').src !== old && !document.querySelector('#download').disabled",
            arg=old,
        )

    expect(page.locator("#metricGrid canvas")).to_be_visible()
    np.testing.assert_array_equal(cv2.imread(str(save("#download", "identity.png"))), a)
    editor = page.locator("#toneEditor")
    renders = []
    page.on(
        "request",
        lambda req: renders.append(req) if req.url.endswith("/render") else None,
    )

    def grab(knot):
        handle = editor.locator(f'[data-knot="{knot}"]')
        handle.scroll_into_view_if_needed()
        xy = handle.bounding_box()
        x, y = xy["x"] + xy["width"] / 2, xy["y"] + xy["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        return x, y

    def drawn():
        # Decode SVG vertices back into 8-bit outputs, independently of the renderer.
        return editor.locator("polyline").evaluate(
            "p => Array.from(p.points, q => Math.round((156-q.y)*255/144))"
        )

    def settled():
        expect(page.locator("#status")).to_contain_text("已更新")

    x, y = grab(64)
    page.mouse.move(x + 30, y - 210, steps=9)
    assert (
        drawn()
        == np.floor(
            np.interp(np.arange(256), [0, 64, 128, 192, 255], [0, 255, 128, 192, 255])
            + 0.5
        )
        .astype(int)
        .tolist()
    )
    page.wait_for_timeout(160)
    assert not renders
    page.keyboard.press("Escape")
    page.mouse.up()
    assert drawn() == list(range(256))
    expect(page.locator("#field-y64")).to_have_value("64")
    assert not renders

    # Interrupted pointer stream and no-motion click neither alter history nor render.
    editor.evaluate("""svg => svg.addEventListener("pointerdown", e => {
        svg.dataset.testPointer = e.pointerId;
    }, {once:true})""")
    x, y = grab(255)
    page.mouse.move(x, y + 90)
    assert drawn()[255] < 255
    editor.evaluate("""svg => svg.dispatchEvent(new PointerEvent('pointercancel', {
        pointerId: Number(svg.dataset.testPointer), bubbles:true
    }))""")
    page.mouse.up()
    assert drawn() == list(range(256))
    grab(128)
    page.mouse.up()
    page.wait_for_timeout(160)
    assert not renders

    x, y = grab(64)
    page.mouse.move(x - 20, y - 210, steps=11)
    page.mouse.up()
    settled()
    expect(page.locator("#slider-y64")).to_have_value("255")
    assert len(renders) == 1
    page.locator("#undo").click()
    settled()
    assert drawn() == list(range(256))
    page.locator("#redo").click()
    settled()
    expect(page.locator("#field-y64")).to_have_value("255")

    # A step change during capture must never commit into either step.
    page.locator("#duplicate").click()
    settled()
    x, y = grab(0)
    page.mouse.move(x, y - 120)
    assert drawn()[0] > 0
    page.locator("#steps button").first.evaluate("button => button.click()")
    page.mouse.up()
    settled()
    expect(page.locator("#field-y0")).to_have_value("0")
    page.locator("#steps button").nth(1).click()
    expect(page.locator("#field-y0")).to_have_value("0")
    page.locator("#remove").click()
    settled()

    # Clamped lower endpoint and keyboard editing in the same pipeline.
    x, y = grab(192)
    page.mouse.move(x, y + 200)
    page.mouse.up()
    settled()
    expect(page.locator("#field-y192")).to_have_value("0")
    page.locator("#field-y64").fill("239")
    settled()
    slider = page.locator("#slider-y64")
    slider.focus()
    slider.press("ArrowRight")
    settled()
    expect(slider).to_be_focused()
    expect(page.locator("#field-y64")).to_have_value("240")
    # Finish with an ordinary (non-clamped) drag and independent pixel/export checks.
    x, y = grab(192)
    scale = editor.evaluate("el => el.getScreenCTM().d")
    page.mouse.move(x - 8, y - 18 * scale * 144 / 255)
    page.mouse.up()
    settled()
    expect(page.locator("#field-y192")).to_have_value("18")
    expect(page.locator("#metricGrid canvas")).to_have_attribute(
        "aria-label", "输入→输出：0→0，64→240，128→128，192→18，255→255"
    )
    xs, ys = [0, 64, 128, 192, 255], [0, 240, 128, 18, 255]
    lut = np.floor(np.interp(np.arange(256), xs, ys) + 0.5).astype(np.uint8)
    assert drawn() == lut.tolist()
    np.testing.assert_array_equal(cv2.imread(str(save("#download", "bgr.png"))), lut[a])
    updated("#field-mode", "select_option", "仅亮度 Y")
    ycc = cv2.cvtColor(a, cv2.COLOR_BGR2YCrCb)
    ycc[:, :, 0] = lut[ycc[:, :, 0]]
    np.testing.assert_array_equal(
        cv2.imread(str(save("#download", "preview.png"))),
        cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR),
    )
    recipe = json.loads(save("#save", "recipe.json").read_text())["steps"][0]
    params = {"mode": "仅亮度 Y", **{f"y{x}": y for x, y in zip(xs, ys)}}
    assert recipe["op"] == "tone_curve" and recipe["params"] == params
    live = json.loads(save("#saveReport", "live.json").read_text())
    assert live["1"]["params"] == params and live["1"]["lut"] == lut.tolist()
    page.locator("#python").click()
    save("#savePy", "offline.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "offline.py",
            "input.png",
            "offline.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "offline.png").read_bytes() == (
        folder / "preview.png"
    ).read_bytes()
    assert json.loads((folder / "offline.json").read_text()) == live
    assert not errors, errors
    print(
        "Chromium: draft, cancel, step switch, single render, undo/redo and keyboard passed; curve vertices, PNG and exported CLI/report match independent LUT."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(16000)
        verify(page, Path(temp))
        browser.close()
