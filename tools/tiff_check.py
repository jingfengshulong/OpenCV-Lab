"""Real TIFF uploads/reference/downloads, offline CLI parity, eviction and resume."""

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
from source_resume_check import run as resume_check


def verify(browser, base, folder):
    context = browser.new_context()
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(base)
    expect(page.locator("#download")).to_be_enabled()
    for element in ("file", "resumeFile", "templateFile"):
        accept = page.locator("#" + element).get_attribute("accept")
        assert {"image/tiff", ".tif", ".tiff"} <= set(accept.split(","))

    a = np.random.default_rng(2).integers(514, 1543, (51, 80, 3), np.uint16)
    b = np.random.default_rng(5).integers(0, 65536, a.shape, np.uint16)
    for name, pixels in [("source.TIF", a), ("reference.tiff", b)]:
        cv2.imwrite(str(folder / name), pixels)
    page.locator("#file").set_input_files(folder / "source.TIF")
    expect(page.locator("#name")).to_have_text("source.TIF")
    source_meta = page.locator("#inMeta")
    expect(source_meta).to_contain_text("80 × 51 · BGR · uint8")
    expect(source_meta).to_contain_text("uint16 · 3 通道 · TIFF")
    expect(source_meta).to_contain_text(f"解码值 {a.min()}–{a.max()}")
    expect(source_meta).to_contain_text("处理值 2–6")

    def decoded(url):
        return cv2.imdecode(
            np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), -1
        )

    np.testing.assert_array_equal(
        decoded(page.locator("#before").get_attribute("src")),
        np.rint(a / 257).astype(np.uint8),
    )
    page.locator("#search").fill("pair_diff")
    page.locator("#library>div button").first.click()
    page.locator("#templateFile").set_input_files(folder / "reference.tiff")
    ref_meta = page.locator("#templateName")
    expect(ref_meta).to_contain_text("reference.tiff")
    expect(ref_meta).to_contain_text("BGR · uint8")
    expect(ref_meta).to_contain_text("uint16 · 3 通道 · TIFF")
    expect(ref_meta).to_contain_text(f"解码值 {b.min()}–{b.max()}")
    expect(page.locator("#saveReport")).to_be_enabled()

    def save(button, name):
        with page.expect_download() as e:
            page.click("#" + button)
        path = folder / name
        e.value.save_as(path)
        return path

    ref = save("saveTemplate", "normalized.png")
    np.testing.assert_array_equal(
        cv2.imread(str(ref)), np.rint(b / 257).astype(np.uint8)
    )
    save("download", "web.png")
    save("saveReport", "web.json")
    page.click("#python")
    save("savePy", "lab.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "lab.py",
            "source.TIF",
            "offline.png",
            "--template",
            "reference.tiff",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "web.png").read_bytes() == (folder / "offline.png").read_bytes()
    assert json.loads((folder / "web.json").read_text()) == json.loads(
        (folder / "offline.json").read_text()
    )
    page.click("#close")
    packet = save("packet", "packet.zip")
    with zipfile.ZipFile(packet) as z:
        assert z.read("template.png") == ref.read_bytes()
        assert z.read("input.png").startswith(b"\x89PNG\r\n\x1a\n")
        assert z.read("result.png") == (folder / "web.png").read_bytes()
    # Cached recall should report the original TIFF; the archive should report the
    # normalized PNGs it actually contains, not stale metadata from the cache.
    source_note, ref_note = source_meta.text_content(), ref_meta.text_content()
    page.reload()
    page.locator("#resume").click()
    expect(source_meta).to_have_text(source_note)
    expect(ref_meta).to_have_text(ref_note)
    expect(page.locator("#download")).to_be_enabled()
    page.locator("#packetFile").set_input_files(packet)
    expect(page.locator("#name")).to_have_text("input.png")
    expect(source_meta).to_contain_text("uint8 · 3 通道 · PNG · 解码值 2–6")
    expect(ref_meta).to_contain_text("uint8 · 3 通道 · PNG")
    expect(page.locator("#download")).to_be_enabled()
    assert "TIFF" not in source_meta.text_content() + ref_meta.text_content()
    # The file name and MIME hint do not determine the decoder.
    rgba = np.zeros((51, 80, 4), np.uint8)
    rgba[:, :, :3] = 123
    rgba[:, 40:, 3] = 255
    page.locator("#file").set_input_files(
        dict(
            name="misleading.tif",
            mimeType="image/tiff",
            buffer=cv2.imencode(".png", rgba)[1].tobytes(),
        )
    )
    expect(page.locator("#name")).to_have_text("misleading.tif")
    expect(source_meta).to_contain_text(
        "uint8 · 4 通道 · PNG · 解码值 0–255（含 alpha）"
    )
    expect(source_meta).to_contain_text("已丢弃透明度")
    expect(source_meta).to_contain_text("处理值 123–123")
    np.testing.assert_array_equal(
        decoded(page.locator("#before").get_attribute("src")), rgba[:, :, :3]
    )
    page.set_viewport_size({"width": 390, "height": 844})
    assert source_meta.evaluate(
        "el => el.clientHeight > 0 && el.scrollWidth <= el.clientWidth"
    )
    assert source_meta.evaluate("el => el.getBoundingClientRect().height <= 88")
    assert not errors, errors
    context.close()
    print(
        "TIFF source/reference, 16-bit RGB normalization, browser PNG and JSON match original TIFF offline replay, PNG experiment archive."
    )


if __name__ == "__main__":
    base = os.getenv("LAB_BASE_URL") or os.getenv("LAB_URL") or "http://127.0.0.1:8765/"
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        verify(browser, base, Path(temp))
        resume_check(browser, base, tiff=True)
        browser.close()
