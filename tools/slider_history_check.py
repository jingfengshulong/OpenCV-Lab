"""Exercise real range gestures, recipe history, PNG and standalone export."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def run(page, folder):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    loc = page.locator
    field = loc("#field-percent")
    slider = loc("#slider-percent")

    def ready():
        expect(loc("#download")).to_be_enabled()
        expect(loc("#notice")).to_be_hidden()

    def save(button, name):
        with page.expect_download() as dl:
            loc("#" + button).click()
        dl.value.save_as(folder / name)
        return folder / name

    def drag(start, end, pause=False):
        slider.scroll_into_view_if_needed()
        box = slider.bounding_box()

        def move(fraction):
            page.mouse.move(
                box["x"] + fraction * box["width"], box["y"] + box["height"] / 2
            )

        move(start)
        page.mouse.down()
        move((start + end) / 2)
        middle = field.input_value()
        if pause:
            page.wait_for_timeout(700)  # Deliberately span the typing merge window.
        move(end)
        page.mouse.up()
        assert middle != field.input_value()
        return middle, field.input_value()

    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    ready()
    y, x = np.indices((100, 100))
    image = np.uint8(np.stack([x + y, 2 * y, 255 * (x >= 50)], axis=2))
    assert cv2.imwrite(str(folder / "input.png"), image)
    loc("#file").set_input_files(folder / "input.png")
    expect(loc("#name")).to_have_text("input.png")
    ready()
    loc("#search").fill("resize")
    loc('[data-library-focus="choose:resize"]').click()
    ready()
    initial = field.input_value()
    original = save("download", "before.png").read_bytes()
    middle, final = drag(0.32, 0.71, pause=True)
    ready()
    edited = save("download", "edited.png").read_bytes()
    loc("#undo").click()
    ready()
    restored = field.input_value()
    print(f"Held drag {initial} -> {middle} (700 ms) -> {final}, undo -> {restored}")
    assert restored == initial
    assert save("download", "undo.png").read_bytes() == original
    loc("#redo").click()
    ready()
    expect(field).to_have_value(final)
    assert save("download", "redo.png").read_bytes() == edited
    recipe = json.loads(save("save", "recipe.json").read_text(encoding="utf-8"))
    assert recipe["steps"] == [
        dict(op="resize", enabled=True, params=dict(percent=int(final), interp="区域"))
    ]
    loc("#python").click()
    save("savePy", "lab.py")
    loc("#close").click()
    subprocess.run(
        [sys.executable, "-I", "lab.py", "input.png", "out.png"],
        cwd=folder,
        check=True,
        timeout=30,
    )
    expected = cv2.resize(image, (int(final), int(final)), interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(
        cv2.imdecode(np.frombuffer(edited, np.uint8), -1), expected
    )
    np.testing.assert_array_equal(cv2.imread(str(folder / "out.png")), expected)
    print("Undo/redo PNG bytes, recipe parameters and isolated Python pixels verified")

    _, first = drag(0.47, 0.23)
    _, second = drag(0.31, 0.55)
    loc("#title").click()
    page.keyboard.press("Control+z")
    print(f"Two drags {final} -> {first} -> {second}, undo -> {field.input_value()}")
    expect(field).to_have_value(first)
    page.keyboard.press("Control+Shift+z")
    expect(field).to_have_value(second)
    loc("#undo").click()
    field.fill("79")
    expect(loc("#redo")).to_be_disabled()
    loc("#undo").click()
    expect(field).to_have_value(first)
    ready()
    assert not errors, errors
    print("Separate drags, shortcuts and redo invalidation verified")


if __name__ == "__main__":
    expect.set_options(timeout=15000)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        )
        run(browser.new_page(viewport={"width": 1390, "height": 960}), Path(tmp))
        browser.close()
        if target := os.getenv("LAB_CHECK_DIR"):
            shutil.copytree(tmp, target)
