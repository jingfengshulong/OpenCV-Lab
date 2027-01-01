"""Two real tabs, generated fixtures only. Run against a local python app.py."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def upload(page, name, level, source=False):
    field, label = ("file", "name") if source else ("templateFile", "templateName")
    image = np.full((32, 48), level, np.uint8)
    page.locator("#" + field).set_input_files(
        dict(
            name=name,
            mimeType="image/png",
            buffer=cv2.imencode(".png", image)[1].tobytes(),
        )
    )
    expect(page.locator("#" + label)).to_contain_text(name)
    expect(page.locator("#download")).to_be_enabled()


def export(page, folder, reference, gain):
    folder.mkdir()

    def get(button, name):
        with page.expect_download() as d:
            page.locator("#" + button).click()
        d.value.save_as(folder / name)

    for button, name in [
        ("download", "web.png"),
        ("saveReport", "web.json"),
        ("saveTemplate", "template.png"),
        ("source", "input.png"),
    ]:
        get(button, name)
    page.locator("#python").click()
    get("savePy", "lab.py")
    page.locator("#close").click()
    with page.expect_download() as packet:
        page.locator("#packet").click()
    with zipfile.ZipFile(packet.value.path()) as z:
        assert z.read("template.png") == (folder / "template.png").read_bytes()
        assert z.read("result.png") == (folder / "web.png").read_bytes()
    subprocess.run(
        [
            sys.executable,
            "-I",
            "lab.py",
            "input.png",
            "offline.png",
            "--template",
            "template.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "web.png").read_bytes() == (folder / "offline.png").read_bytes()
    report = json.loads((folder / "web.json").read_bytes())
    assert report == json.loads((folder / "offline.json").read_bytes())
    assert report["1"]["mae"] == 50 - reference
    assert np.all(cv2.imread(str(folder / "web.png"), 0) == gain * (50 - reference))
    print(
        folder.name, "independent PNG, report and packet verified. MAE", 50 - reference
    )


def verify(context, folder):
    errors = []
    a, b = context.new_page(), context.new_page()
    for page, name, level in [(a, "A", 10), (b, "B1", 20)]:
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto("http://127.0.0.1:8765/")
        expect(page.locator("#download")).to_be_enabled()
        upload(page, "source-" + name + ".png", 50, source=True)
        page.locator("#search").fill("pair_diff")
        page.locator("#library>div button").first.click()
        upload(page, name + ".png", level)
    a.locator("#field-gain").fill("2")
    expect(a.locator("#saveReport")).to_be_enabled()
    upload(b, "B2.png", 30)
    # Both sliders issue independent debounced renders.
    a.locator("#field-gain").fill("3")
    b.locator("#field-gain").fill("4")
    for page in [a, b]:
        expect(page.locator("#saveReport")).to_be_enabled()
    export(a, folder / "A", 10, 3)
    export(b, folder / "B", 30, 4)
    # A is still usable after seven newer references. The next upload should
    # evict an older B entry, because A was just used again.
    for i in range(3, 9):
        upload(b, f"B{i}.png", i)
    a.locator("#field-gain").fill("4")
    expect(a.locator("#saveReport")).to_be_enabled()
    upload(b, "B9.png", 9)
    a.locator("#field-gain").fill("5")
    expect(a.locator("#saveReport")).to_be_enabled()
    # Exceed the documented capacity without touching A.
    for i in range(10, 18):
        upload(b, f"B{i}.png", i)
    a.locator("#field-gain").fill("6")
    expect(a.locator("#notice")).to_contain_text("参考图缓存已失效")
    for button in ["download", "packet", "saveReport", "python"]:
        expect(a.locator("#" + button)).to_be_disabled()
    upload(a, "A-again.png", 10)
    expect(a.locator("#notice")).to_be_hidden()
    export(a, folder / "recovered", 10, 6)
    assert not errors, errors
    print(
        "Two tabs: active LRU hit, explicit expiry after 8 misses, re-upload, no silent substitution or JS errors."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        verify(browser.new_context(), Path(tmp))
        browser.close()
        if target := os.getenv("LAB_CHECK_DIR"):
            shutil.copytree(tmp, target)
