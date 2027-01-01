"""Real browser Fourier silhouette pair, different geometry and isolated exports."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(page, folder):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    a = np.zeros((74, 98), np.uint8)
    cv2.rectangle(a, (12, 16), (78, 55), 255, -1)
    b = 255 - np.rot90(a).copy()
    for name, image in (
        ("source.png", a),
        ("ref.png", b),
        ("blank.png", np.full_like(b, 255)),
    ):
        cv2.imwrite(str(folder / name), image)
    page.goto(os.environ["LAB_URL"] + "/?demo=contour_fourier_compare")
    expect(page.locator("#metricTitle")).to_have_text("傅里叶轮廓 · 正负频率能量配对")
    page.locator("#file").set_input_files(folder / "source.png")
    page.locator("#field-ref_side").select_option("暗前景")

    def upload_ref(name):
        page.locator("#templateFile").set_input_files(folder / name)
        expect(page.locator("#templateName")).to_contain_text(name)

    upload_ref("blank.png")
    expect(page.locator("#notice")).to_contain_text("参考图分割后")
    upload_ref("ref.png")
    page.locator("#field-samples").select_option("64")
    page.locator("#field-harmonics").fill("32")
    expect(page.locator("#metricGrid div").first).to_contain_text("64 / 32")
    expect(page.locator("#metricGrid div").nth(4)).to_contain_text("0.000000")
    expect(page.locator("#download")).to_be_enabled()

    def save(selector, name):
        with page.expect_download() as event:
            page.locator(selector).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    save("#saveReport", "web.json")
    live = json.loads((folder / "web.json").read_text())["1"]
    assert live["source"]["size"] == [98, 74] and live["reference"]["size"] == [74, 98]
    assert live["sample_count"] == 64 and len(live["source"]["paired_magnitudes"]) == 32
    assert live["l2_distance"] < 0.00001
    page.locator("#python").click()
    save("#savePy", "full.py")
    page.locator("#close").click()
    page.locator("#exportStep").click()
    save("#stepInputPng", "step-input.png")
    save("#stepReference", "step-ref.png")
    save("#stepPython", "step.py")
    page.locator("#exitStepExport").click()
    for script, src, ref in (
        ("full.py", "source.png", "ref.png"),
        ("step.py", "step-input.png", "step-ref.png"),
    ):
        subprocess.run(
            [
                sys.executable,
                "-I",
                script,
                src,
                script + ".png",
                "--template",
                ref,
                "--report",
                script + ".json",
            ],
            cwd=folder,
            check=True,
            timeout=30,
        )
        assert (folder / (script + ".png")).read_bytes() == (
            folder / "web.png"
        ).read_bytes()
        assert json.loads((folder / (script + ".json")).read_text()) == json.loads(
            (folder / "web.json").read_text()
        )

    page.locator("#search").fill("傅里叶 双图 dft")
    page.locator("#galleryOpen").click()
    expect(page.locator("#galleryGrid article")).to_have_count(1)
    expect(page.locator("#galleryGrid img.galleryOutput")).to_be_visible()
    page.locator("#galleryExit").click()
    assert not errors, errors
    print(
        "Fourier contour differing sizes/polarity, sampling and harmonic controls, gallery and full/step PNG/JSON exact"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ["CHROMIUM_PATH"], args=["--no-sandbox"]
        )
        verify(browser.new_page(), Path(tmp))
        browser.close()
