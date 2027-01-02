"""Exercise the four-point picker, sizing and offline export through a live browser."""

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


def verify(page, folder):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=perspective")
    expect(page.locator("#title")).to_have_text("四点透视")
    a = np.random.default_rng(9).integers(256, size=(101, 101, 3), dtype=np.uint8)
    (folder / "source.png").write_bytes(cv2.imencode(".png", a)[1].tobytes())
    page.locator("#file").set_input_files(folder / "source.png")
    expect(page.locator("#name")).to_have_text("source.png")
    expect(page.locator("#steps small").first).to_contain_text("101×101")
    page.locator("#field-canvas").select_option(label="按边长估计")
    expect(page.locator("#field-out_w")).to_be_disabled()
    page.locator("#editGeo").click()
    inputs = page.locator("#geoNumbers input")
    for i, number in enumerate([10, 20, 70, 20, 70, 50, 10, 50]):
        inputs.nth(i).fill(str(number))
    expect(page.locator("#geoOutput")).to_contain_text("61 × 31")
    page.locator("#geoApply").click()
    expect(page.locator("#steps small").first).to_contain_text("61×31")

    def save(button, name):
        with page.expect_download() as d:
            page.locator(button).click()
        d.value.save_as(folder / name)

    save("#download", "auto.png")
    np.testing.assert_array_equal(cv2.imread(str(folder / "auto.png")), a[20:51, 10:71])
    page.locator("#field-canvas").select_option(label="指定尺寸")
    page.locator("#field-out_w").fill("4096")
    page.locator("#field-out_h").fill("1025")
    expect(page.locator("#notice")).to_contain_text("4,194,304")
    expect(page.locator("#download")).to_be_disabled()
    page.locator("#field-out_w").fill("31")
    page.locator("#field-out_h").fill("16")
    expect(page.locator("#steps small").first).to_contain_text("31×16")
    save("#download", "custom.png")
    np.testing.assert_array_equal(
        cv2.imread(str(folder / "custom.png")), a[20:51:2, 10:71:2]
    )
    save("#save", "recipe.json")
    params = json.loads((folder / "recipe.json").read_text())["steps"][0]["params"]
    assert (params["canvas"], params["out_w"], params["out_h"]) == ("指定尺寸", 31, 16)
    page.locator("#python").click()
    save("#savePy", "offline.py")
    subprocess.run(
        [sys.executable, "-I", "offline.py", "source.png", "offline.png"],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "offline.png").read_bytes() == (folder / "custom.png").read_bytes()
    page.locator("#close").click()

    # Import a complete pre-sampling recipe with a non-square label image.
    labels = np.zeros((17, 31), np.uint8)
    labels[:, 4:14] = 37
    labels[4:13, 12:26] = 255
    cv2.imwrite(str(folder / "labels.png"), labels)
    page.locator("#file").set_input_files(folder / "labels.png")
    expect(page.locator("#name")).to_have_text("labels.png")
    old = {
        "version": 1,
        "steps": [
            {
                "op": "perspective",
                "enabled": True,
                "params": {
                    "x1": 0,
                    "y1": 0,
                    "x2": 100,
                    "y2": 0,
                    "x3": 90,
                    "y3": 100,
                    "x4": 0,
                    "y4": 75,
                    "canvas": "指定尺寸",
                    "out_w": 47,
                    "out_h": 23,
                },
            }
        ],
    }
    (folder / "old.json").write_text(json.dumps(old), encoding="utf-8")
    page.locator("#json").set_input_files(folder / "old.json")
    expect(page.locator("#steps small").first).to_contain_text("47×23")
    expect(page.locator("#field-interp")).to_have_value("线性")
    expect(page.locator("#field-edge")).to_have_value("填黑")
    mat = cv2.getPerspectiveTransform(
        np.float32([(0, 0), (30, 0), (27, 16), (0, 12)]),
        np.float32([(0, 0), (46, 0), (46, 22), (0, 22)]),
    )
    save("#download", "linear.png")
    linear = cv2.imread(str(folder / "linear.png"), 0)
    np.testing.assert_array_equal(linear, cv2.warpPerspective(labels, mat, (47, 23)))
    assert set(np.unique(linear)) - {0, 37, 255}

    page.locator("#field-edge").select_option("复制")
    with page.expect_response(
        lambda r: (
            r.url.endswith("/api/render")
            and r.request.post_data_json["recipe"]["steps"][0]["params"]["interp"]
            == "最近邻"
        )
    ) as render:
        page.locator("#field-interp").select_option("最近邻")
    details = render.value.json()["details"]
    assert len(details) == 1 and "report" not in details
    save("#download", "nearest.png")
    nearest = cv2.imread(str(folder / "nearest.png"), 0)
    np.testing.assert_array_equal(
        nearest,
        cv2.warpPerspective(
            labels,
            mat,
            (47, 23),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REPLICATE,
        ),
    )
    assert set(np.unique(nearest)) == {0, 37, 255}
    save("#save", "nearest.json")
    assert json.loads((folder / "nearest.json").read_text())["steps"][0]["params"] == {
        **old["steps"][0]["params"],
        "interp": "最近邻",
        "edge": "复制",
    }
    page.locator("#python").click()
    save("#savePy", "nearest.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "nearest.py",
            "labels.png",
            "replay.png",
            "--report",
            "report.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "nearest.png").read_bytes() == (folder / "replay.png").read_bytes()
    assert json.loads((folder / "report.json").read_text()) == {}
    assert not errors, errors
    print(
        "Chromium perspective: picker, bounded canvas, exact legacy linear and nearest class mask, recipe and independent PNG/report parity."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(16000)
        verify(page, Path(temp))
        browser.close()
