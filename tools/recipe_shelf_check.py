"""Exercise explicit local recipe persistence, cross-tab visibility and image-safe load."""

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


def verify(context, folder):
    base = os.getenv("LAB_URL", "http://127.0.0.1:8765")
    page, other = context.new_page(), context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    for p in [other, page]:
        p.goto(base + "/?demo=pair_diff")
        expect(p.locator("#download")).to_be_enabled()
    other.locator("#openShelf").click()
    expect(other.locator("#shelfList option")).to_have_count(0)

    def upload(id_, name, image):
        page.locator(id_).set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", image)[1].tobytes(),
            )
        )

    def get(id_, name):
        with page.expect_download() as ev:
            page.locator(id_).click()
        ev.value.save_as(folder / name)

    a = np.random.default_rng(27).integers(0, 256, (50, 70, 3), dtype=np.uint8)
    b = np.roll(a, 5, axis=1)
    upload("#file", "private-main.png", a)
    upload("#templateFile", "private-ref.png", b)
    expect(page.locator("#templateName")).to_contain_text("private-ref.png")
    expect(page.locator("#download")).to_be_enabled()
    get("#save", "before.json")
    get("#download", "before.png")
    page.locator("#openShelf").click()
    page.locator("#shelfName").fill("边缘比较")
    page.locator("#shelfSave").click()
    expect(page.locator("#shelfStatus")).to_contain_text("已保存「边缘比较」")
    expect(other.locator("#shelfList option")).to_have_count(1)
    page.locator("#shelfName").fill("边缘比较")
    page.locator("#shelfSave").click()
    expect(page.locator("#shelfStatus")).to_contain_text("已存在")
    expect(page.locator("#shelfList option")).to_have_count(1)
    entries = json.loads(page.evaluate("localStorage.getItem(labShelf.key)"))
    assert entries == [
        {"name": "边缘比较", "recipe": json.loads((folder / "before.json").read_text())}
    ]
    assert "private-" not in json.dumps(entries)
    get("#shelfExport", "shelf.json")
    backup = json.loads((folder / "shelf.json").read_text())
    assert backup == {
        "format": "opencv-lab-recipe-shelf",
        "version": 1,
        "recipes": entries,
    }
    page.reload()
    expect(page.locator("#download")).to_be_enabled()
    page.locator("#openShelf").click()
    expect(page.locator("#shelfList option")).to_have_count(1)

    # Fresh browser profile has no localStorage, session, images or recipe.
    fresh = context.browser.new_context()
    page, other = fresh.new_page(), fresh.new_page()
    page.on("pageerror", lambda e: errors.append(str(e)))
    for target in [page, other]:
        target.goto(base + "/?demo=pair_diff")
        expect(target.locator("#download")).to_be_enabled()
    other.locator("#openShelf").click()
    expect(other.locator("#shelfList option")).to_have_count(0)
    upload("#file", "new-main.png", a)
    upload("#templateFile", "new-ref.png", b)
    expect(page.locator("#templateName")).to_contain_text("new-ref.png")
    page.locator("#search").fill("invert")
    page.locator('[data-library-focus="choose:invert"]').click()
    expect(page.locator("#title")).to_contain_text("反色")
    get("#save", "other.json")
    page.locator("#openShelf").click()
    with page.expect_file_chooser() as chooser:
        page.locator("#shelfImport").click()
    chooser.value.set_files(folder / "shelf.json")
    expect(page.locator("#shelfStatus")).to_contain_text("已导入 1")
    expect(other.locator("#shelfList option")).to_have_count(1)
    page.locator("#shelfBackupFile").set_input_files(folder / "shelf.json")
    expect(page.locator("#shelfStatus")).to_contain_text("已存在")
    assert json.loads(page.evaluate("localStorage.getItem(labShelf.key)")) == entries
    page.locator("#closeShelf").click()
    get("#save", "still-edited.json")
    assert (folder / "still-edited.json").read_bytes() == (
        folder / "other.json"
    ).read_bytes()
    page.locator("#openShelf").click()
    page.locator("#shelfLoad").click()
    expect(page.locator("#shelfTitle")).not_to_be_visible()
    expect(page.locator("#templateName")).to_contain_text("new-ref.png")
    expect(page.locator("#name")).to_contain_text("new-main.png")
    expect(page.locator("#download")).to_be_enabled()
    get("#save", "after.json")
    get("#download", "after.png")
    assert (folder / "after.png").read_bytes() == (folder / "before.png").read_bytes()
    assert json.loads((folder / "after.json").read_text()) == entries[0]["recipe"]
    page.locator("#python").click()
    get("#savePy", "standalone.py")
    page.keyboard.press("Escape")
    for name, img in [("a.png", a), ("b.png", b)]:
        (folder / name).write_bytes(cv2.imencode(".png", img)[1].tobytes())
    subprocess.run(
        [
            sys.executable,
            "-I",
            "standalone.py",
            "a.png",
            "offline.png",
            "--template",
            "b.png",
        ],
        cwd=folder,
        check=True,
        timeout=60,
    )
    assert (folder / "offline.png").read_bytes() == (folder / "after.png").read_bytes()
    page.locator("#undo").click()
    get("#save", "undo.json")
    assert json.loads((folder / "undo.json").read_text()) == json.loads(
        (folder / "other.json").read_text()
    )
    page.locator("#openShelf").click()
    # A response arriving after closing the shelf must never replace a new edit.
    held = []
    page.route("**/api/recipe", lambda route: held.append(route))
    with page.expect_request("**/api/recipe"):
        page.locator("#shelfLoad").click()
    page.locator("#closeShelf").click()
    held[0].fulfill(json=entries[0]["recipe"])
    page.unroute("**/api/recipe")
    get("#save", "cancel.json")
    assert json.loads((folder / "cancel.json").read_text()) == json.loads(
        (folder / "other.json").read_text()
    )
    page.locator("#openShelf").click()
    page.once("dialog", lambda d: d.dismiss())
    page.locator("#shelfRemove").click()
    expect(page.locator("#shelfList option")).to_have_count(1)
    page.once("dialog", lambda d: d.accept())
    page.locator("#shelfRemove").click()
    expect(other.locator("#shelfList option")).to_have_count(0)
    page.locator("#closeShelf").click()
    page.evaluate(
        """Object.defineProperty(window, 'localStorage', {get() {throw new DOMException('denied','SecurityError')}})"""
    )
    page.locator("#openShelf").click()
    expect(page.locator("#shelfStatus")).to_contain_text("浏览器未允许")
    page.locator("#shelfName").fill("不会保存")
    expect(page.locator("#shelfSave")).to_be_disabled()
    expect(page.locator("#shelfImport")).to_be_disabled()
    fresh.close()
    assert not errors, errors
    print(
        "Chromium: portable backup import into empty profile, no implicit apply, named save/reload, duplicate rejection, cross-tab sync, original/reference unchanged, undo, stale-load cancellation, storage denial, confirmed deletion and identical standalone PNG."
    )


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        verify(browser.new_context(), Path(tmp))
        browser.close()
