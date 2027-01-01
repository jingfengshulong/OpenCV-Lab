"""Genuine browser LBP controls, reference handling, gallery and export parity."""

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
    a = np.zeros((35, 62), np.uint8)
    a[:, 31:] = (np.indices((35, 31)).sum(axis=0) % 2) * 180
    b = a[:, ::-1].copy()
    for name, image in (("source.png", a), ("ref.png", b), ("bad.png", b[:-1])):
        cv2.imwrite(str(folder / name), image)
    page.goto(os.environ["LAB_URL"] + "/?demo=lbp_compare")
    expect(page.locator("#metricTitle")).to_have_text("双图 LBP · 归一化纹理直方图")
    page.locator("#file").set_input_files(folder / "source.png")

    def upload_ref(name):
        page.locator("#templateFile").set_input_files(folder / name)
        expect(page.locator("#templateName")).to_contain_text(name)

    upload_ref("bad.png")
    expect(page.locator("#notice")).to_contain_text("尺寸不同")
    upload_ref("ref.png")
    expect(page.locator("#metricGrid div").nth(1)).to_contain_text("256")
    page.locator("#field-coding").select_option("循环均匀 10 类")
    expect(page.locator("#metricGrid div").nth(1)).to_contain_text("10")
    expect(page.locator("#metricGrid div").nth(2)).to_contain_text("0.000000")
    page.locator("#field-grid").fill("2")
    expect(page.locator("#metricGrid div").nth(1)).to_contain_text("40")
    expect(page.locator("#metricGrid div").nth(2)).not_to_contain_text("0.000000")
    page.locator("#field-radius").fill("3")
    page.locator("#field-offset").fill("7")
    expect(page.locator("#download")).to_be_enabled()

    def save(selector, name):
        with page.expect_download() as event:
            page.locator(selector).click()
        event.value.save_as(folder / name)

    save("#download", "web.png")
    save("#saveReport", "web.json")
    live = json.loads((folder / "web.json").read_text())["1"]
    assert live["descriptor_length"] == 40
    assert live["params"] == {
        "radius": 3,
        "offset": 7,
        "coding": "循环均匀 10 类",
        "grid": 2,
    }
    pixels = cv2.imread(str(folder / "web.png"), 0)
    assert pixels.shape == a.shape and set(np.unique(pixels)) <= {0, 255}
    assert live["mismatch_pixels"] == np.count_nonzero(pixels)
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

    page.locator("#search").fill("LBP 双图 calcHist")
    page.locator("#galleryOpen").click()
    expect(page.locator("#galleryGrid article")).to_have_count(1)
    expect(page.locator("#galleryGrid img.galleryOutput")).to_be_visible()
    page.locator("#galleryExit").click()
    assert not errors, errors
    print(
        "LBP global/grid, coding/radius/offset controls, mismatch, actual gallery and full/step export exact"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ["CHROMIUM_PATH"],
            args=["--no-sandbox"],
        )
        verify(browser.new_page(), Path(tmp))
        browser.close()
