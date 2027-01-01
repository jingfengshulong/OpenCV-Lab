"""Exercise experiment ZIP download, full-versus-step preview, replay, and stale callbacks."""

import base64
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


def file(name, data, mime="image/png"):
    return {"name": name, "mimeType": mime, "buffer": data}


def verify(page):
    errors, downloads, held = [], [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("download", lambda d: downloads.append(d))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    button = page.locator("#packet")
    expect(button).to_be_enabled()
    source = np.arange(48 * 65, dtype=np.uint8).reshape(48, 65)
    ref = 255 - source
    source_file = file("synthetic.png", cv2.imencode(".png", source)[1].tobytes())
    ref_file = file("ref.png", cv2.imencode(".png", ref)[1].tobytes())
    page.locator("#file").set_input_files(source_file)
    expect(page.locator("#name")).to_have_text("synthetic.png")
    steps = [
        {"op": "pair_blend", "params": {"weight": 0.5}, "enabled": True},
        {"op": "invert", "params": {}, "enabled": True},
    ]
    recipe = {"version": 1, "steps": steps}
    page.locator("#json").set_input_files(
        file("pair.json", json.dumps(recipe).encode(), "application/json")
    )
    expect(page.locator("#pickTemplate")).to_be_visible()
    expect(button).to_be_disabled()
    page.locator("#templateFile").set_input_files(ref_file)
    expect(page.locator("#templateName")).to_contain_text("ref.png")
    expect(button).to_be_enabled()
    final_png = base64.b64decode(
        page.locator("#after").get_attribute("src").split(",")[1]
    )
    page.locator("#intermediate").click()
    expect(page.locator("#status")).to_contain_text("第 1 步")
    assert final_png != base64.b64decode(
        page.locator("#after").get_attribute("src").split(",")[1]
    )
    with page.expect_download() as event:
        button.click()
    assert event.value.suggested_filename == "opencv-experiment.zip"
    packet = event.value.path()
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(packet) as archive:
        assert archive.read("result.png") == final_png
        assert json.loads(archive.read("recipe.json")) == recipe
        assert (
            "template.png" in archive.namelist()
            and "mask.png" not in archive.namelist()
        )
        archive.extractall(folder)
        root = Path(folder)
        command = next(
            s.strip().split()
            for s in (root / "README.txt").read_text(encoding="utf-8").splitlines()
            if s.strip().startswith("python lab.py ")
        )
        subprocess.run([sys.executable, *command[1:]], cwd=root, check=True)
        assert (root / "replay.png").read_bytes() == final_png
        assert json.loads((root / "replay-report.json").read_text()) == {}

    page.route("**/api/experiment", lambda route: held.append(route))
    with page.expect_request(lambda r: r.url.endswith("/api/experiment")):
        button.click()
    expect(button).to_be_disabled()
    page.locator("#final").click()  # invalidates the pending download
    expect(page.locator("#status")).to_contain_text("最终结果")
    held.pop().fulfill(
        status=200, content_type="application/zip", body=packet.read_bytes()
    )
    # Process the stale response body and any scheduled browser download before checking.
    page.wait_for_timeout(350)
    assert len(downloads) == 1 and not errors, (len(downloads), errors)
    expect(button).to_be_enabled()


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1200, "height": 850})
        page.set_default_timeout(12000)
        verify(page)
        browser.close()
        print("双图实验包下载、整条结果、独立复跑、过期下载抑制均通过")
