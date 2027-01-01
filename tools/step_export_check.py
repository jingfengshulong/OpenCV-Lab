"""Download just the selected step and replay the files outside the workbench."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def run(page, folder):
    errors, renders = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request",
        lambda r: (
            renders.append(r.post_data_json) if r.url.endswith("/api/render") else None
        ),
    )
    loc = page.locator
    export = loc("#exportStep")
    buttons = loc("#steps button")
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    expect(export).to_be_enabled()

    def upload(image, name, field="#file"):
        loc(field).set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", image)[1].tobytes(),
            )
        )
        expect(loc("#name" if field == "#file" else "#templateName")).to_contain_text(
            name
        )

    def load(steps):
        loc("#json").set_input_files(
            dict(
                name="pipeline.json",
                mimeType="application/json",
                buffer=json.dumps(dict(version=1, steps=steps)).encode(),
            )
        )
        expect(buttons).to_have_count(len(steps))

    def save(button, path, exact=True):
        with page.expect_download() as event:
            loc("#" + button).click()
        if exact:
            assert event.value.suggested_filename == path.name
        event.value.save_as(path)
        return path

    def pixels(path, expected):
        np.testing.assert_array_equal(
            cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), -1), expected
        )

    def replay(dest, step, source, expected, ref=None, report_step=None):
        dest.mkdir()
        expect(loc("#stepPython")).to_be_visible()
        if os.getenv("LAB_CHECK_DIR"):
            loc("#stepExport").screenshot(path=dest / "dialog.png")
        pixels(save("stepInputPng", dest / "input.png"), source)
        save("stepPython", dest / "lab.py")
        data = json.loads(
            save("stepRecipe", dest / "step.json").read_text(encoding="utf-8")
        )
        assert data == dict(version=1, steps=[step])
        cmd = ["lab.py", "input.png", "result.png"]
        if ref is not None:
            pixels(save("stepReference", dest / "template.png"), ref)
            cmd += ["--template", "template.png", "--mask", "mask.png"]
        else:
            expect(loc("#stepReference")).to_have_count(0)
        expect(loc("#stepCommand")).to_have_text("python " + " ".join(cmd))
        loc("#exitStepExport").click()
        if report_step is not None:
            full_report = json.loads(
                save("saveReport", dest / "full-report.json", False).read_text()
            )
            expected_report = {"1": full_report[str(report_step)]}
        else:
            expected_report = {}
        cmd += ["--report", "report.json"]
        subprocess.run([sys.executable, "-I", *cmd], cwd=dest, check=True, timeout=30)
        assert json.loads((dest / "report.json").read_text()) == expected_report
        pixels(dest / "result.png", expected)
        loc("#intermediate").click()
        expect(loc("#download")).to_be_enabled()
        preview = save("download", dest / "preview.png", False)
        assert preview.read_bytes() == (dest / "result.png").read_bytes()
        print(
            dest.name,
            "single-step recipe, actual input, isolated CLI and preview verified",
        )

    y, x = np.indices((60, 96))
    a = np.uint8(np.stack([5 * x % 256, 3 * y, x + y], axis=2))
    upload(a, "source.png")
    pipeline = [
        dict(op="crop", enabled=True, params=dict(x=25, y=0, width=50, height=100)),
        dict(op="invert", enabled=False, params={}),
        dict(op="resize", enabled=True, params=dict(percent=50, interp="区域")),
        dict(op="invert", enabled=True, params={}),
    ]
    load(pipeline)
    expect(export).to_be_enabled()
    buttons.nth(1).click()
    expect(loc("#download")).to_be_enabled()
    expect(export).to_be_disabled()
    buttons.nth(2).click()
    expect(export).to_be_enabled()
    loc("#field-percent").fill("999")
    expect(export).to_be_disabled()
    loc("#field-percent").fill("75")
    expect(export).to_be_enabled()
    pipeline[2]["params"]["percent"] = 75
    cropped = a[:, 24:72]
    resized = cv2.resize(cropped, (36, 45), interpolation=cv2.INTER_AREA)
    pixels(save("download", folder / "final.png", False), 255 - resized)
    count = len(renders)
    export.click()
    expect(loc("#stepInfo")).to_contain_text("第 1 步输出")
    expect(loc("#stepPython")).to_be_visible()
    assert len(renders) == count + 1 and renders[-1]["recipe"]["steps"] == pipeline[:1]
    replay(folder / "middle", pipeline[2], cropped, resized)
    assert (
        json.loads(
            save("save", folder / "full.json", False).read_text(encoding="utf-8")
        )["steps"]
        == pipeline
    )

    # A failed prefix must never be silently substituted with the original.
    page.route(
        "**/api/render",
        lambda route: route.fulfill(status=404, json={"error": "测试失效"}),
        times=1,
    )
    export.click()
    expect(loc("#stepInfo")).to_contain_text("测试失效")
    expect(loc("#stepFiles button")).to_have_count(0)
    loc("#exitStepExport").click()
    page.route(
        "**/api/render",
        lambda route: route.fulfill(
            json={"image": {"width": 1, "height": 1, "type": "灰度"}}
        ),
        times=1,
    )
    export.click()
    expect(loc("#stepInfo")).to_contain_text("与预览不符")
    expect(loc("#stepFiles button")).to_have_count(0)
    loc("#exitStepExport").click()
    # Leave the old prefix waiting after JSON decoding, then replace the source.
    page.evaluate("""() => {
      const read = Response.prototype.json;
      Response.prototype.json = async function() {
        Response.prototype.json = read;
        const body = await read.call(this);
        document.body.dataset.waitingPrefix = 'true';
        await new Promise(resolve => window.releasePrefix = resolve);
        delete document.body.dataset.waitingPrefix;
        return body;
      };
    }""")
    export.click()
    expect(loc("body")).to_have_attribute("data-waiting-prefix", "true")
    upload(255 - a, "replacement.png")
    expect(loc("#stepExport")).not_to_be_visible()
    expect(export).to_be_enabled()
    export.click()
    expect(loc("#stepPython")).to_be_visible()
    page.evaluate("window.releasePrefix()")
    expect(loc("#stepFiles button")).to_have_count(3)
    pixels(save("stepInputPng", folder / "replacement-input.png", False), 255 - cropped)
    loc("#exitStepExport").click()
    print("Disabled, invalid, failed and superseded input states verified")

    loc("#file").set_input_files(folder / "middle/input.png")
    expect(loc("#name")).to_have_text("input.png")
    loc("#json").set_input_files(folder / "middle/step.json")
    expect(buttons).to_have_count(1)
    expect(export).to_be_enabled()
    pixels(save("download", folder / "reloaded.png", False), resized)
    print("Downloaded single-step JSON + input reimport matches")

    step = dict(
        op="mask_logic",
        enabled=True,
        params=dict(
            marks=[],
            threshold=127,
            combine="仅参考",
            edge=0,
            invert="正常",
            output="前景黑底",
        ),
    )
    load([step, pipeline[3]])
    expect(loc("#notice")).to_contain_text("参考")
    expect(export).to_be_disabled()
    ref = np.uint8(np.indices(cropped.shape[:2])[1] * 5)
    upload(ref, "ref.png", "#templateFile")
    expect(export).to_be_enabled()
    page.set_viewport_size(dict(width=390, height=800))
    count = len(renders)
    export.click()
    expect(loc("#stepReference")).to_be_visible()
    assert len(renders) == count
    assert loc("#stepExport").evaluate("d=>d.scrollWidth<=d.clientWidth")
    mask = np.uint8(ref > 127) * 255
    replay(
        folder / "mask", step, cropped, cv2.copyTo(cropped, mask), ref, report_step=1
    )
    pixels(folder / "mask/mask.png", mask)
    print(
        "Narrow viewport, required reference, optional output mask and zero first-step renders verified"
    )

    # A measured, reference-dependent terminal step after a real crop and
    # bypass. Tight transparent output changes dimensions; the exported input
    # and separate mask must still be the full pre-step grid, not the BGRA result.
    page.set_viewport_size(dict(width=1390, height=960))
    upload(a, "full-source.png")
    terminal = json.loads(json.dumps(step))
    terminal["params"]["output"] = "紧裁透明"
    load(
        [
            pipeline[0],
            pipeline[1],
            terminal,
            dict(op="invert", enabled=False, params={}),
        ]
    )
    upload(ref, "cropped-ref.png", "#templateFile")
    buttons.nth(2).click()
    expect(export).to_be_enabled()
    count = len(renders)
    export.click()
    expect(loc("#stepInfo")).to_contain_text("第 1 步输出")
    expect(loc("#stepPython")).to_be_visible()
    assert len(renders) == count + 1 and renders[-1]["recipe"]["steps"] == pipeline[:1]
    alpha = cv2.cvtColor(cropped, cv2.COLOR_BGR2BGRA)
    alpha[:, :, 3] = mask
    alpha[mask == 0] = 0
    x, y, w, h = cv2.boundingRect(mask)
    transparent = alpha[y : y + h, x : x + w].copy()
    replay(folder / "transparent", terminal, cropped, transparent, ref, report_step=3)
    pixels(folder / "transparent/mask.png", mask)
    assert not errors, errors
    print(
        "Intermediate reference + tight transparent mask and reindexed structural report verified"
    )


if __name__ == "__main__":
    expect.set_options(timeout=10000)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        )
        page = browser.new_page(viewport={"width": 1390, "height": 960})
        page.set_default_timeout(10000)
        run(page, Path(tmp))
        browser.close()
        if target := os.getenv("LAB_CHECK_DIR"):
            shutil.copytree(tmp, target)
