"""Real browser pair comparison, reference selection and both Python export paths."""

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
    y, x = np.mgrid[:35, :63]
    a, b = np.uint8(x * 3), np.uint8(y * 3)
    for name, image in (
        ("source.png", a),
        ("ref.png", b),
        ("flat.png", np.zeros_like(a)),
        ("bad.png", b[:-1]),
    ):
        cv2.imwrite(str(folder / name), image)
    page.goto(os.environ["LAB_URL"] + "/?demo=hog_compare")
    expect(page.locator("#metricTitle")).to_have_text("双图 HOG · 原生 L2-Hys 描述子")
    page.locator("#file").set_input_files(folder / "source.png")

    def upload_ref(name):
        page.locator("#templateFile").set_input_files(folder / name)
        expect(page.locator("#templateName")).to_contain_text(name)

    upload_ref("bad.png")
    expect(page.locator("#notice")).to_contain_text("尺寸不同")
    upload_ref("flat.png")
    expect(page.locator("#metricGrid")).to_contain_text("未定义（零向量）")
    upload_ref("ref.png")
    expect(page.locator("#metricGrid")).to_contain_text("0.000000")
    page.locator("#field-cell").fill("8")
    page.locator("#field-bins").fill("6")
    expect(page.locator("#metricGrid")).to_contain_text("56 × 32")
    expect(page.locator("#metricGrid div").nth(2)).to_contain_text("432")
    expect(page.locator("#download")).to_be_enabled()

    def save(selector, name):
        with page.expect_download() as event:
            page.locator(selector).click()
        event.value.save_as(folder / name)

    def replay(script, source, reference, prefix):
        subprocess.run(
            [
                sys.executable,
                "-I",
                script,
                source,
                prefix + ".png",
                "--template",
                reference,
                "--report",
                prefix + ".json",
            ],
            cwd=folder,
            check=True,
            timeout=30,
        )
        assert (folder / (prefix + ".png")).read_bytes() == (
            folder / "web.png"
        ).read_bytes()
        assert json.loads((folder / (prefix + ".json")).read_text()) == json.loads(
            (folder / "web.json").read_text()
        )

    save("#download", "web.png")
    save("#saveReport", "web.json")
    live = json.loads((folder / "web.json").read_text())["1"]
    assert live["descriptor_length"] == 432 and live["discarded_right_bottom"] == [7, 3]
    np.testing.assert_array_equal(
        cv2.imread(str(folder / "web.png"), 0), cv2.absdiff(a[:32, :56], b[:32, :56])
    )
    page.locator("#python").click()
    save("#savePy", "full.py")
    page.locator("#close").click()
    replay("full.py", "source.png", "ref.png", "full")
    page.locator("#exportStep").click()
    expect(page.locator("#stepPython")).to_be_visible()
    save("#stepInputPng", "step-input.png")
    save("#stepReference", "step-ref.png")
    save("#stepPython", "step.py")
    page.locator("#exitStepExport").click()
    replay("step.py", "step-input.png", "step-ref.png", "step")
    page.locator("#search").fill("HOG 描述子 双图")
    page.locator("#galleryOpen").click()
    expect(page.locator("#galleryGrid article")).to_have_count(1)
    expect(page.locator("#galleryGrid img.galleryOutput")).to_be_visible()
    page.locator("#galleryExit").click()
    assert not errors, errors
    print(
        "Native HOG pair, zero/mismatched references, controls, real gallery, full and selected-step PNG/JSON exact"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ["CHROMIUM_PATH"], args=["--no-sandbox"]
        )
        verify(browser.new_page(), Path(tmp))
        browser.close()
