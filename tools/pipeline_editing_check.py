"""Exercise step duplication, history and portable exports in a real local workbench."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = os.getenv("LAB_URL", "http://127.0.0.1:8765")
ROOT = Path(__file__).resolve().parents[1]


def verify(page, folder):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(URL)
    copy = page.locator("#duplicate")
    rows = page.locator("#steps button")

    def ready():
        expect(page.locator("#download")).to_be_enabled(timeout=15000)
        expect(page.locator("#notice")).to_be_hidden()

    def save(button, name):
        with page.expect_download() as dl:
            page.locator("#" + button).click()
        dl.value.save_as(folder / name)
        return (folder / name).read_bytes()

    def exported():
        return json.loads(save("save", "recipe.json"))

    def load(steps):
        with page.expect_response("**/api/recipe"):
            page.set_input_files(
                "#json",
                {
                    "name": "pipeline.json",
                    "mimeType": "application/json",
                    "buffer": json.dumps(
                        {"version": 1, "steps": steps}, separators=(",", ":")
                    ).encode(),
                },
            )
        expect(rows).to_have_count(len(steps))
        ready()

    def selected(index):
        expect(rows.nth(index)).to_have_class("active", timeout=1000)

    ready()
    start = json.loads((ROOT / "recipes/flange-edges.json").read_bytes())["steps"]
    start[1]["params"].update(k=7, sigma=2.5)
    load(start)
    rows.nth(1).click()
    page.locator("#field-k").fill("")
    expect(copy).to_be_disabled()
    page.locator("#field-k").fill("7")
    copy.click()
    selected(2)
    expected = start[:2] + start[1:]
    assert exported() == {"version": 1, "steps": expected}
    # Pipeline undo and redo each act on the insertion as a single edit.
    page.keyboard.press("Control+z")
    selected(1)
    assert exported()["steps"] == start
    page.keyboard.press("Control+Shift+Z")
    selected(2)
    assert exported()["steps"] == expected
    page.locator("#field-k").fill("11")
    page.locator("#field-sigma").fill("3")
    expect(page.locator("#field-k")).to_have_value("11")
    expected[2] = {**start[1], "params": {"k": 11, "sigma": 3}}
    assert exported()["steps"] == expected
    page.click("#left")
    selected(1)
    expected[1], expected[2] = expected[2], expected[1]
    assert exported()["steps"] == expected
    page.keyboard.press("Meta+z")
    selected(2)
    page.keyboard.press("Control+y")
    selected(1)
    # Native text undo is not a pipeline command; the same applies inside a modal.
    search = page.locator("#search")
    search.focus()
    search.press_sequentially("blur")
    page.keyboard.press("Control+z")
    assert search.input_value() in ("", "b", "bl", "blu")
    assert exported()["steps"] == expected
    ready()
    page.click("#python")
    page.keyboard.press("Control+z")
    expect(page.locator("#code")).to_be_visible()
    save("savePy", "lab.py")
    page.click("#close")
    assert exported()["steps"] == expected
    save("source", "input.png")
    preview = save("download", "preview.png")
    subprocess.run(
        [sys.executable, "lab.py", "input.png", "output.png"], cwd=folder, check=True
    )
    assert (folder / "output.png").read_bytes() == preview
    print(
        "Middle insertion, independent parameters, reorder, keyboard history, text/modal "
        "isolation, exact JSON and byte-identical standalone Python PNG: OK"
    )

    # Disabled state is copied verbatim. 15 -> 16, cancel/redo, then full and empty guards.
    gray = {**start[0], "enabled": False}
    load([gray] * 15)
    rows.nth(3).click()
    copy.click()
    expect(rows.nth(4)).to_have_class("active off")
    expect(copy).to_be_disabled()
    expect(copy).to_have_attribute("title", "已满 16 步")
    assert exported()["steps"] == [gray] * 16
    page.click("#undo")
    expect(rows).to_have_count(15)
    expect(copy).to_be_enabled()
    page.keyboard.press("Meta+Shift+Z")
    expect(rows).to_have_count(16)
    load([])
    expect(copy).to_be_disabled()
    print("Disabled state, correct selection, 16-step and empty pipeline guards: OK")

    # Exercise nested strokes through the paint UI and exported JSON (not an API mock).
    search.fill("手绘选区")
    page.locator('[data-library-focus="choose:paint_mask"]').click()
    ready()
    page.locator("#field-edge").fill("2")
    page.select_option("#field-output", "紧裁透明")
    ready()
    expect(copy).to_be_disabled()
    page.click("#enable")
    copy.click()
    pair = exported()["steps"]
    assert len(pair) == 2 and pair[0] == pair[1] and not pair[1]["enabled"]
    orig_marks = pair[0]["params"]["marks"]
    assert orig_marks and orig_marks[0][2]
    # Check even arrays that ordinary form edits replace rather than mutate in place.
    assert page.evaluate("""() => {
        const [a,b] = steps.map(s=>s.params.marks);
        return a !== b && a[0] !== b[0] && a[0][2] !== b[0][2] && a[0][2][0] !== b[0][2][0];
    }""")
    page.click("#drawMarks")
    page.click("#clearPaint")
    page.click("#applyPaint")
    pair = exported()["steps"]
    assert pair[0]["params"]["marks"] == orig_marks and pair[1]["params"]["marks"] == []
    page.click("#undo")
    assert exported()["steps"][1]["params"]["marks"] == orig_marks
    heavy = {
        **pair[0],
        "params": {
            **pair[0]["params"],
            "marks": [[1, 4, [[3000 + i, 6000 - i] for i in range(1600)]]],
        },
    }
    load([heavy] * 3)
    copy.click()
    expect(page.locator("#notice")).to_contain_text("复制后配方过大")
    assert exported()["steps"] == [heavy] * 3
    assert not errors, errors
    print(
        "Oversize-copy atomic refusal, terminal-output guard, permitted disabled copy, independent nested points "
        "and undoable copy-only paint edit: OK"
    )


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as root:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        verify(browser.new_page(viewport={"width": 1440, "height": 870}), Path(root))
        browser.close()
