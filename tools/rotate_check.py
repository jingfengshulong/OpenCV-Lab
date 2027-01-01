"""Real Chromium native rotation options, old recipe, and both export routes."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(page, folder):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    a = np.zeros((17, 31), np.uint8)
    a[2:13, 3:23] = 255
    cv2.imwrite(str(folder / "mask.png"), a)
    legacy = dict(
        version=1,
        steps=[dict(op="rotate", enabled=True, params=dict(angle=37, scale=0.85))],
    )
    (folder / "legacy.json").write_text(json.dumps(legacy), encoding="utf-8")
    page.goto(os.environ["LAB_URL"] + "/?demo=rotate")
    title, grid = page.locator("#metricTitle"), page.locator("#metricGrid")
    expect(title).to_have_text("中心旋转 · 源 → 目标矩阵")
    page.locator("#file").set_input_files(folder / "mask.png")
    expect(page.locator("#name")).to_have_text("mask.png")
    page.locator("#json").set_input_files(folder / "legacy.json")
    expect(page.locator("#field-angle")).to_have_value("37")
    expect(page.locator("#field-scale")).to_have_value("0.85")
    expect(page.locator("#field-interp")).to_have_value("线性")
    expect(page.locator("#field-edge")).to_have_value("填黑")
    expect(grid).to_contain_text("15, 8")
    expect(grid).to_contain_text("INTER_LINEAR")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)

    mat = cv2.getRotationMatrix2D((15, 8), 37, 0.85)
    save("#download", "legacy.png")
    linear = cv2.imread(str(folder / "legacy.png"), 0)
    np.testing.assert_array_equal(linear, cv2.warpAffine(a, mat, (31, 17)))
    assert any(0 < i < 255 for i in np.unique(linear))
    page.locator("#field-interp").select_option("最近邻")
    page.locator("#field-edge").select_option("镜像")
    expect(grid).to_contain_text("INTER_NEAREST")
    expect(grid).to_contain_text("BORDER_REFLECT_101")
    save("#download", "nearest.png")
    nearest = cv2.imread(str(folder / "nearest.png"), 0)
    np.testing.assert_array_equal(
        nearest,
        cv2.warpAffine(
            a, mat, (31, 17), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101
        ),
    )
    assert set(np.unique(nearest)) <= {0, 255}
    page.locator("#field-interp").select_option("Lanczos")
    page.locator("#field-edge").select_option("循环")
    expect(grid).to_contain_text("INTER_LANCZOS4")
    expect(grid).to_contain_text("BORDER_WRAP")
    save("#download", "web.png")
    save("#saveReport", "web.json")
    np.testing.assert_array_equal(
        cv2.imread(str(folder / "web.png"), 0),
        cv2.warpAffine(
            a, mat, (31, 17), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_WRAP
        ),
    )
    live = json.loads((folder / "web.json").read_text())
    assert live["1"]["params"] == dict(
        angle=37, scale=0.85, interp="Lanczos", edge="循环"
    )
    np.testing.assert_array_equal(live["1"]["source_to_output_2x3"], mat)
    assert live["1"]["output_wh"] == [31, 17]
    page.locator("#python").click()
    save("#savePy", "full.py")
    page.locator("#close").click()
    page.locator("#exportStep").click()
    expect(page.locator("#stepPython")).to_be_visible()
    save("#stepInputPng", "step-input.png")
    save("#stepPython", "step.py")
    page.locator("#exitStepExport").click()
    for prefix, source in (("full", "mask.png"), ("step", "step-input.png")):
        subprocess.run(
            [
                sys.executable,
                "-I",
                prefix + ".py",
                source,
                prefix + ".png",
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
        assert json.loads((folder / (prefix + ".json")).read_text()) == live
    page.locator("#search").fill("中心旋转")
    page.locator("#galleryOpen").click()
    expect(page.locator("#galleryGrid article")).to_have_count(1)
    expect(page.locator("#galleryGrid img.galleryOutput")).to_be_visible()
    page.locator("#galleryExit").click()
    assert not errors, errors
    print(
        "rotate: legacy exact, nearest mask, Lanczos/wrap, non-square matrix, full/step PNG + JSON, gallery OK"
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.environ["CHROMIUM_PATH"])
        page = browser.new_page()
        page.set_default_timeout(20000)
        expect.set_options(timeout=20000)
        verify(page, Path(tmp))
        browser.close()
