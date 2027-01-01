"""Real workbench: pick paired pixels, round-trip JSON, run the downloaded script."""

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
    loc = page.locator
    page.goto(
        os.getenv("LAB_URL", "http://127.0.0.1:8765").rstrip("/")
        + "/?demo=landmark_affine"
    )
    expect(loc("#metricTitle")).to_contain_text("三对点仿射")
    expect(loc("#metricGrid")).to_contain_text("500×720")
    loc("#editLandmarks").click()
    expect(loc("#landmarkInput")).to_be_visible()
    expect(loc("#landmarkViews input").first).to_have_value("159")
    for width, height in [(390, 844), (1366, 825)]:
        page.set_viewport_size({"width": width, "height": height})
        dialog = loc("#landmarks")
        dialog.screenshot(path=folder / f"editor-{width}.png")
        assert dialog.evaluate("d=>d.scrollWidth<=d.clientWidth+1")
    loc("#cancelLandmarks").click()

    def get(button, name):
        with page.expect_download() as event:
            loc("#" + button).click()
        path = folder / name
        event.value.save_as(path)
        return path

    def upload(button, name, image, label):
        loc("#" + button).set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", image)[1].tobytes(),
            )
        )
        expect(loc("#" + label)).to_contain_text(name)

    # The editor must show a cropped prefix, ignoring a disabled inversion.
    recipe = json.loads(get("save", "demo.json").read_text())
    recipe["steps"][:0] = [
        dict(op="crop", enabled=True, params=dict(x=25, y=0, width=50, height=100)),
        dict(op="invert", enabled=False, params={}),
    ]
    loc("#json").set_input_files(
        dict(
            name="setup.json",
            mimeType="application/json",
            buffer=json.dumps(recipe).encode(),
        )
    )
    expect(loc("#steps button")).to_have_count(3)
    expect(loc("#notice")).to_contain_text("参考图")
    loc("#editLandmarks").click()
    expect(loc("#notice")).to_contain_text("先上传参考图")
    a = np.zeros((80, 160, 3), np.uint8)
    a[:, :40] = [67, 82, 103]
    a[:, 120:] = [180, 51, 32]
    src = [(12, 14), (66, 19), (38, 67)]
    for (x, y), color in zip(
        src, [(32, 145, 250), (212, 185, 67), (112, 249, 168)], strict=True
    ):
        cv2.circle(a, (40 + x, y), 6, color, -1)
    cv2.rectangle(a, (87, 36), (92, 45), (188, 143, 84), -1)
    expected = np.zeros((100, 110, 3), np.uint8)
    expected[10:90, 9:89] = np.rot90(a[:, 40:120], -1)
    dst = [(88 - y, 10 + x) for x, y in src]
    upload("file", "synthetic.png", a, "name")
    upload("templateFile", "target.png", expected, "templateName")
    expect(loc("#download")).to_be_enabled()
    original = get("save", "initial.json").read_bytes()
    loc("#editLandmarks").click()
    expect(loc("#landmarkViews")).to_contain_text("第 3 步输入 · 80 × 80")
    expect(loc("#landmarkViews")).to_contain_text("参考图 · 110 × 100")

    def place(side, point):
        canvas = loc("#landmark" + side)
        box = canvas.bounding_box()
        w, h = (80, 80) if side == "Input" else (110, 100)
        x, y = point
        page.mouse.click(
            box["x"] + (x + 0.5) * box["width"] / w,
            box["y"] + (y + 0.5) * box["height"] / h,
        )
        fields = canvas.locator("xpath=../..").locator("input")
        expect(fields.first).to_have_value(str(x))
        expect(fields.last).to_have_value(str(y))

    place("Input", src[0])
    loc("#cancelLandmarks").click()
    assert get("save", "canceled.json").read_bytes() == original
    loc("#editLandmarks").click()
    expect(loc("#landmarkInput")).to_be_visible()
    for i, (p, q) in enumerate(zip(src, dst, strict=True)):
        loc("#landmarkPairs button").nth(i).click()
        place("Input", p)
        place("Reference", dst[0] if i == 2 else q)
    expect(loc("#applyLandmarks")).to_be_disabled()
    expect(loc("#landmarkStatus")).to_contain_text("参考图三点")
    place("Reference", (dst[2][0], dst[2][1] + 1))
    yfield = loc("#landmarkViews input").last
    yfield.fill("100")
    expect(loc("#applyLandmarks")).to_be_disabled()
    yfield.fill(str(dst[2][1]))
    expect(loc("#applyLandmarks")).to_be_enabled()
    loc("#applyLandmarks").click()
    expect(loc("#download")).to_be_enabled()
    loc("#undo").click()
    assert get("save", "undone.json").read_bytes() == original
    loc("#redo").click()
    expect(loc("#download")).to_be_enabled()
    loc("#field-interp").select_option("最近邻")
    expect(loc("#saveReport")).to_be_enabled()
    loc("#transform summary").click()
    expect(loc("#matrix")).to_be_visible()
    for button, name in [
        ("source", "input.png"),
        ("saveTemplate", "template.png"),
        ("download", "web.png"),
        ("saveReport", "web.json"),
        ("save", "recipe.json"),
    ]:
        get(button, name)
    np.testing.assert_array_equal(cv2.imread(str(folder / "web.png")), expected)
    report = json.loads((folder / "web.json").read_text())
    d = report["3"]
    assert d["valid_pixels"] == 80 * 80 and d["coverage"] == 6400 / 11000
    assert d["mae_gray"] == d["mse_gray"] == d["rmse_gray"] == 0
    assert d["psnr_gray_db"] is None
    assert d["matrix_direction"] == "input_to_reference"
    np.testing.assert_allclose(
        d["matrix"], [[0, -1, 88], [1, 0, 10], [0, 0, 1]], atol=1e-10
    )
    np.testing.assert_array_equal(d["input_points"], src)
    np.testing.assert_array_equal(d["reference_points"], dst)
    assert d["rmse_px"] < 1e-10 and max(d["residuals_px"]) < 1e-10
    expect(page.locator("#metricGrid")).to_contain_text("有效区灰度 RMSE / PSNR")
    page.click("#scan")
    page.select_option("#variable", "x1")
    page.fill("#values", "15, 16, 17")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("3 / 3 组有效", timeout=20000)
    for key in (
        "coverage",
        "valid_pixels",
        "mae_gray",
        "mse_gray",
        "rmse_gray",
        "psnr_gray_db",
    ):
        page.select_option("#scanMetric", label="第 3 步 · landmark_affine · " + key)
    page.click("#exitBoard")
    loc("#python").click()
    get("savePy", "lab.py")
    loc("#close").click()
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
        timeout=60,
    )
    assert (folder / "web.png").read_bytes() == (folder / "offline.png").read_bytes()
    assert report == json.loads((folder / "offline.json").read_text())
    # Invalidate the fit from ordinary recipe fields; a stale report must not export.
    loc("#field-x2").fill(loc("#field-x1").input_value())
    loc("#field-y2").fill(loc("#field-y1").input_value())
    expect(loc("#notice")).to_contain_text("输入图三点")
    expect(loc("#download")).to_be_disabled()
    expect(loc("#saveReport")).to_be_disabled()
    loc("#json").set_input_files(folder / "recipe.json")
    expect(loc("#notice")).to_contain_text("参考图")
    upload("templateFile", "restored.png", expected, "templateName")
    expect(loc("#download")).to_be_enabled()
    assert (
        get("download", "restored.png").read_bytes()
        == (folder / "web.png").read_bytes()
    )
    assert json.loads(get("saveReport", "restored.json").read_text()) == report
    # A missing prefix or a late decode must never apply an old landmark set.
    page.route(
        "**/api/render",
        lambda route: route.fulfill(status=404, json={"error": "前序输入已失效"}),
        times=1,
    )
    loc("#editLandmarks").click()
    expect(loc("#landmarkStatus")).to_contain_text("前序输入已失效")
    expect(loc("#applyLandmarks")).to_be_disabled()
    loc("#cancelLandmarks").click()
    page.evaluate("""() => {
        const decode = HTMLImageElement.prototype.decode;
        HTMLImageElement.prototype.decode = async function () {
          HTMLImageElement.prototype.decode = decode;
          await decode.call(this);
          document.body.dataset.hold = 'yes';
          await new Promise(done => window.resumePrefix = done);
          delete document.body.dataset.hold;
        };
    }""")
    loc("#editLandmarks").click()
    expect(loc("body")).to_have_attribute("data-hold", "yes")
    expect(loc("#applyLandmarks")).to_be_disabled()
    upload("templateFile", "changed.png", expected[:70, :90], "templateName")
    expect(loc("#landmarks")).not_to_be_visible()
    expect(loc("#download")).to_be_enabled()
    loc("#editLandmarks").click()
    expect(loc("#landmarkViews")).to_contain_text("参考图 · 90 × 70")
    page.evaluate("() => {window.resumePrefix(); delete window.resumePrefix}")
    expect(loc("#landmarkViews section")).to_have_count(2)
    expect(loc("#landmarkViews")).to_contain_text("参考图 · 90 × 70")
    canvas = loc("#landmarkInput")
    box = canvas.bounding_box()
    page.mouse.move(box["x"] + 2, box["y"] + 2)
    page.mouse.down()
    page.mouse.move(box["x"] + box["width"] + 4, box["y"] + box["height"] + 5, steps=3)
    page.mouse.up()
    expect(loc("#landmarkViews input").nth(0)).to_have_value("79")
    expect(loc("#landmarkViews input").nth(1)).to_have_value("79")
    page.keyboard.press("Escape")
    assert (
        get("save", "after-cancel.json").read_bytes()
        == (folder / "recipe.json").read_bytes()
    )
    print(
        "Prefix error, late decode after reference replacement, clamped drag and Escape verified."
    )
    assert not errors, errors
    print(
        "Chromium manual affine: demo, narrow/desktop, crop and bypass, missing reference, actual pair clicks, pixel edits, invalid/recovered triangles, cancel, undo/redo, exact forward matrix and native pixels. Re-imported recipe and standalone Python reproduce identical PNG and equal JSON."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        folder = Path(tmp).resolve()
        b = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        p = b.new_page(viewport={"width": 1366, "height": 825})
        p.set_default_timeout(12000)
        verify(p, folder)
        b.close()
        if target := os.getenv("LAB_CHECK_DIR"):
            # Preserve the CLI's refusal to overwrite an existing report.
            shutil.copytree(folder, target)
