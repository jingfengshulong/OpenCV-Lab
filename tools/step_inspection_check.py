"""Chromium regression for step inputs, independent pixel truth and stale responses."""

import base64
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

if __package__:
    from .inspection_check import check_report
else:
    from inspection_check import check_report


def run(page, folder):
    errors, renders = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request",
        lambda r: (
            renders.append(r.post_data_json) if r.url.endswith("/api/render") else None
        ),
    )
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    loc = page.locator
    expect(loc("#compare")).to_be_enabled()

    def download(button, name):
        with page.expect_download() as event:
            loc("#" + button).click()
        path = folder / name
        event.value.save_as(path)
        return path

    def upload(image, name="synthetic.png"):
        loc("#file").set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", image)[1].tobytes(),
            )
        )
        expect(loc("#name")).to_have_text(name)
        expect(loc("#compare")).to_be_enabled()

    def inspect():
        expect(loc("#compare")).to_be_enabled()
        loc("#compare").click()
        expect(loc("#inspector")).to_be_visible()
        expect(loc("#inspectBase")).to_have_value("original")

    def check_input(target, previous, source, result, *, enabled=True, suffix=""):
        loc("#inspectBase").select_option("step_input")
        expect(loc("#baseLabel")).to_have_text(f"第 {target} 步输入")
        expect(loc("#charts strong").first).to_contain_text(f"第 {target} 步输入")
        for layer, image in [("frontLayer", source), ("backLayer", result)]:
            url = loc("#" + layer).get_attribute("src")
            buf = np.frombuffer(base64.b64decode(url.split(",")[1]), np.uint8)
            np.testing.assert_array_equal(cv2.imdecode(buf, cv2.IMREAD_COLOR), image)
        report = json.loads(
            download("saveInspect", f"step-{target}{suffix}.json").read_text()
        )
        assert report["schema"] == "opencv-lab/step-inspection-v1"
        assert "original" not in report and report["step_enabled"] is enabled
        assert (report["target_step"], report["previous_step"]) == (target, previous)
        check_report(report["step_input"], source)
        check_report(report["result"], result)

    y, x = np.indices((60, 96))
    a = np.uint8(
        np.stack([(x * 5 + y) % 256, (x + 7 * y) % 256, (x * 2 + y) % 256], axis=2)
    )
    upload(a)
    recipe = {
        "version": 1,
        "steps": [
            dict(op="crop", enabled=True, params=dict(x=25, y=0, width=50, height=100)),
            dict(op="invert", enabled=False, params={}),
            dict(op="resize", enabled=True, params=dict(percent=50, interp="区域")),
            dict(op="invert", enabled=True, params={}),
            dict(op="invert", enabled=False, params={}),
        ],
    }

    def load(data):
        loc("#json").set_input_files(
            dict(
                name="pipeline.json",
                mimeType="application/json",
                buffer=json.dumps(data).encode(),
            )
        )
        expect(loc("#steps button")).to_have_count(len(data["steps"]))
        expect(loc("#compare")).to_be_enabled()

    load(recipe)
    crop = a[:, 24:72]
    half = cv2.resize(crop, (24, 30), interpolation=cv2.INTER_AREA)
    final = 255 - half
    steps = loc("#steps button")
    steps.first.click()  # editing step 1 must not override the final-view target
    expect(loc("#compare")).to_be_enabled()
    before = download("save", "before.json").read_bytes()
    assert json.loads(before) == recipe
    n = len(renders)
    inspect()
    check_input(4, 3, half, final)
    assert (
        len(renders) == n + 1 and renders[-1]["recipe"]["steps"] == recipe["steps"][:3]
    )
    loc("#exitInspect").click()
    loc("#intermediate").click()
    inspect()
    n = len(renders)
    check_input(1, None, a, crop)
    assert len(renders) == n
    loc("#exitInspect").click()
    steps.nth(1).click()
    inspect()
    n = len(renders)
    check_input(2, 1, crop, crop, enabled=False)
    expect(loc("#compareNote")).to_contain_text("已禁用")
    assert len(renders) == n
    loc("#exitInspect").click()

    steps.nth(2).click()
    inspect()
    n = len(renders)
    loc("#profileDetails summary").click()
    check_input(3, 1, crop, half)
    expect(loc("#compareNote")).to_contain_text("尺寸不同")
    box = loc("#wipe").bounding_box()
    assert abs(box["width"] / box["height"] - 48 / 60) < 0.001
    loc("#plane").select_option("0")
    loc("#split").fill("25")
    for key, img in [("before", crop), ("after", half)]:
        h, w = img.shape[:2]
        pixel = ", ".join(map(str, img[h // 2, w // 4, ::-1]))
        expect(loc("#probe-" + key)).to_contain_text(
            f"({w // 4}, {h // 2}) RGB {pixel}"
        )
    loc("#profilePos").fill("43")
    expect(loc("#profileInfo")).to_contain_text("第 3 步输入")
    records = list(
        csv.DictReader(download("saveProfile", "profile.csv").read_text().splitlines())
    )
    expected = []
    for label, img, j in [
        ("step_input", crop, 43),
        ("result", half, math.floor(43 * 29 / 59 + 0.5)),
    ]:
        expected.extend(
            dict(image=label, axis="row", channel="r", x=str(i), y=str(j), value=str(v))
            for i, v in enumerate(img[j, :, 2])
        )
    assert records == expected
    loc("#inspector").screenshot(path=folder / "step-input.png")
    loc("#inspectBase").select_option("original")
    expect(loc("#profileInfo")).to_contain_text("原图")
    report = json.loads(download("saveInspect", "original.json").read_text())
    assert report["schema"] == "opencv-lab/inspection-v1" and "step_input" not in report
    check_report(report["original"], a)
    loc("#inspectBase").select_option("step_input")
    expect(loc("#baseLabel")).to_have_text("第 3 步输入")
    assert (
        len(renders) == n + 1 and renders[-1]["recipe"]["steps"] == recipe["steps"][:1]
    )
    loc("#exitInspect").click()
    assert download("save", "recipe.json").read_bytes() == before
    np.testing.assert_array_equal(
        cv2.imread(str(download("download", "preview.png"))), half
    )
    download("source", "source.png")
    loc("#python").click()
    download("savePy", "lab.py")
    loc("#close").click()
    loc("#final").click()
    expect(loc("#download")).to_be_enabled()
    np.testing.assert_array_equal(
        cv2.imread(str(download("download", "final.png"))), final
    )
    print(
        "Verified step 1/2/3/4, disabled and trailing skips, full PNGs, probes, all stats, native CSV, prefix-only requests and unchanged recipe."
    )

    inspect()
    page.route(
        "**/api/render",
        lambda route: route.fulfill(status=404, json={"error": "测试失败"}),
        times=1,
    )
    loc("#inspectBase").select_option("step_input")
    expect(loc("#compareNote")).to_contain_text("已恢复原图")
    expect(loc("#inspectBase")).to_have_value("original")
    expect(loc("#saveInspect")).to_be_enabled()
    check_report(
        json.loads(download("saveInspect", "fallback.json").read_text())["original"], a
    )
    check_input(4, 3, half, final)
    loc("#exitInspect").click()

    # Delay a real decoded prefix. Abort alone cannot stop a queued decode callback.
    for action in ["switch", "replace"]:
        inspect()
        page.evaluate("""() => {
          const decode = HTMLImageElement.prototype.decode;
          HTMLImageElement.prototype.decode = async function () {
            HTMLImageElement.prototype.decode = decode;
            await decode.call(this);
            document.body.dataset.decoding = "true";
            await new Promise(resolve => window.finishDecode = resolve);
            delete document.body.dataset.decoding;
          };
        }""")
        loc("#inspectBase").select_option("step_input")
        expect(loc("body")).to_have_attribute("data-decoding", "true")
        expect(loc("#saveInspect")).to_be_disabled()
        expect(loc("#saveProfile")).to_be_disabled()
        if action == "switch":
            loc("#inspectBase").select_option("original")
        else:
            loc("#exitInspect").click()
            loc("#field-percent").fill("75")
            expect(loc("#compare")).to_be_enabled()
            upload(255 - a, "changed.png")
            expect(loc("#outMeta")).to_contain_text("36 × 45")
            inspect()
        page.evaluate("() => { window.finishDecode(); delete window.finishDecode; }")
        expect(loc("#baseLabel")).to_have_text("原图")
        if action == "replace":
            large = cv2.resize(255 - crop, (36, 45), interpolation=cv2.INTER_AREA)
            check_input(4, 3, large, 255 - large, suffix="-edited")
        loc("#exitInspect").click()
    load({"version": 1, "steps": [recipe["steps"][1]]})
    inspect()
    expect(loc("#inspectBase option").last).to_be_disabled()
    loc("#exitInspect").click()
    # Re-import the actual downloads through the UI, then break only a later step.
    upload(cv2.imread(str(folder / "source.png")), "restored.png")
    loc("#json").set_input_files(folder / "recipe.json")
    expect(steps).to_have_count(5)
    expect(loc("#download")).to_be_enabled()
    assert (
        download("download", "restored.png").read_bytes()
        == (folder / "final.png").read_bytes()
    )
    missing_ref = dict(op="pair_diff", enabled=True, params=dict(space="BGR", gain=1))
    loc("#json").set_input_files(
        dict(
            name="missing-reference.json",
            mimeType="application/json",
            buffer=json.dumps(
                {"version": 1, "steps": [*recipe["steps"], missing_ref]}
            ).encode(),
        )
    )
    expect(steps).to_have_count(6)
    expect(loc("#status")).to_have_text("未更新")
    expect(loc("#compare")).to_be_disabled()
    steps.nth(2).click()
    loc("#intermediate").click()
    inspect()
    check_input(3, 1, crop, half, suffix="-later-failure")
    loc("#exitInspect").click()
    expect(loc("#python")).to_be_disabled()
    print(
        "Recipe JSON and source re-import reproduce byte-identical PNG. A missing downstream reference blocks final analysis but leaves valid intermediate input available."
    )
    assert not errors, errors
    print(
        "Verified failure recovery, retry, late decode after switch/reopen, edited prefix, new upload, all-disabled final and no JS errors."
    )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        folder = Path(os.getenv("LAB_CHECK_DIR", tmp)).resolve()
        folder.mkdir(exist_ok=True, parents=True)
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 1375})
        page.set_default_timeout(10000)
        run(page, folder)
        browser.close()
        if os.getenv("LAB_URL") is None:
            subprocess.run(
                [sys.executable, "-I", "lab.py", "source.png", "replay.png"],
                cwd=folder,
                check=True,
            )
            np.testing.assert_array_equal(
                cv2.imread(str(folder / "replay.png")),
                cv2.imread(str(folder / "final.png")),
            )
            print(
                "Downloaded Python, run in isolation from the intermediate view, matches final PNG exactly."
            )
