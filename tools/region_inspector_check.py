"""Local ROI selection on actual browser frames, checked against NumPy and cv2."""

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


def verify_report(path, image, source, step, a, b):
    data = json.loads(path.read_text(encoding="utf-8"))
    h, w = image.shape[:2]
    assert data["schema"] == "opencv-lab/roi-v1"
    assert (data["image"], data["step"]) == (source, step)
    assert (data["image_width"], data["image_height"]) == (w, h)
    left, right = sorted([a[0], b[0]])
    top, bottom = sorted([a[1], b[1]])
    roi = image[top : bottom + 1, left : right + 1]
    rows, cols = roi.shape[:2]
    assert data["rect"] == dict(x=left, y=top, width=cols, height=rows), data["rect"]
    assert data["pixel_count"] == rows * cols
    planes = (
        [cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), *cv2.split(roi)]
        if roi.ndim == 3
        else [roi] * 4
    )
    for key, chan in zip(("gray", "b", "g", "r"), planes, strict=True):
        hist = np.bincount(chan.ravel(), minlength=256)
        assert data["histograms"][key] == hist.tolist()
        p = data["planes"][key]
        assert (p["minimum"], p["maximum"]) == (chan.min(), chan.max())
        np.testing.assert_allclose(
            [p["mean"], p["std"]], [chan.mean(), chan.std()], atol=1e-9, rtol=0
        )
    assert "private" not in str(data)
    print(
        path.name,
        source,
        data["rect"],
        rows * cols,
        "pixels verified across 4 × 256 bins",
    )
    return data


def run(page, folder):
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on(
        "request", lambda req: requests.append(req.url) if "/api/" in req.url else None
    )
    loc = page.locator
    fields = loc("#segmentControls input")

    def save(button, name):
        with page.expect_download() as dl:
            loc("#" + button).click()
        if button == "saveProfile":
            assert dl.value.suggested_filename == "opencv-lab-roi.json"
        path = folder / name
        dl.value.save_as(path)
        return path

    def upload(img, name):
        cv2.imwrite(str(folder / name), img)
        loc("#file").set_input_files(folder / name)
        expect(loc("#name")).to_have_text(name)
        expect(loc("#compare")).to_be_enabled()

    def empty():
        expect(loc("#saveProfile")).to_be_disabled()
        expect(loc("#regionStats")).to_be_hidden()
        expect(loc("#regionOutline")).to_be_hidden()
        assert fields.evaluate_all("fs=>fs.every(f=>f.value==='')")

    def inspect():
        expect(loc("#compare")).to_be_enabled()
        loc("#compare").click()
        loc("#profileDetails summary").click()
        loc("#profileAxis").select_option("region")
        expect(loc("#saveProfile")).to_have_text("下载选区 JSON")
        expect(loc("#profilePlot")).to_be_hidden()
        empty()

    def pick(img, point):
        h, w = img.shape[:2]
        loc("#wipe").scroll_into_view_if_needed()
        box = loc("#wipe").bounding_box()
        page.mouse.click(
            box["x"] + (point[0] + 0.5) * box["width"] / w,
            box["y"] + (point[1] + 0.5) * box["height"] / h,
        )

        # Probe text can wrap on hover. It must not shift the selected grid.
        moved = loc("#wipe").bounding_box()
        assert abs(moved["y"] - box["y"]) < 1 and abs(moved["x"] - box["x"]) < 1
        assert loc("#segmentControls input").evaluate_all("fs=>fs.map(f=>f.value)")[
            :2
        ] != ["", ""]

    def check_box(img, a, b):
        frame = loc("#wipe").bounding_box()
        # SVG geometry follows pixel edges. Playwright's bounding_box also
        # counts half the 2px outline stroke on each side.
        bounds = loc("#regionOutline").evaluate(
            "el=>el.getBoundingClientRect().toJSON()"
        )
        for i, (pos, dim) in enumerate([("x", "width"), ("y", "height")]):
            scale = frame[dim] / img.shape[1 - i]
            assert abs(bounds[pos] - frame[pos] - min(a[i], b[i]) * scale) < 0.1
            assert abs(bounds[dim] - (abs(a[i] - b[i]) + 1) * scale) < 0.1

    def check(name, img, source, step, a, b):
        pick(img, a)
        expect(loc("#saveProfile")).to_be_disabled()
        expect(loc("#regionStats")).to_be_hidden()
        pick(img, b)
        expect(loc("#regionStats")).to_be_visible()
        data = verify_report(
            save("saveProfile", name + ".json"), img, source, step, a, b
        )
        expect(loc("#profileInfo")).to_contain_text(str(data["pixel_count"]) + " 像素")
        check_box(img, a, b)
        for idx, key in enumerate(["gray", "b", "g", "r"]):
            stats = data["planes"][key]
            cells = loc("#regionRows tr").nth(idx).locator("td").all_text_contents()
            np.testing.assert_allclose(
                list(map(float, cells)),
                [stats[k] for k in ["mean", "std", "minimum", "maximum"]],
                rtol=0,
                atol=0.005001,
            )

    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    expect(loc("#compare")).to_be_enabled()
    y, x = np.indices((80, 120))
    a = np.uint8(np.stack([x + 2 * y, 3 * y, 255 * (x >= 60)], axis=2))
    a[10:20, 12:28] = [200, 81, 37]
    upload(a, "private-source.png")
    recipe = dict(
        version=1,
        steps=[
            dict(op="crop", enabled=True, params=dict(x=25, y=0, width=50, height=100)),
            dict(op="invert", enabled=True, params={}),
        ],
    )
    loc("#json").set_input_files(
        dict(
            name="pipeline.json",
            mimeType="application/json",
            buffer=json.dumps(recipe).encode(),
        )
    )
    expect(loc("#steps button")).to_have_count(2)
    expect(loc("#compare")).to_be_enabled()
    crop = a[:, 30:90]
    result = 255 - crop
    before = save("download", "before.png").read_bytes()
    np.testing.assert_array_equal(
        cv2.imdecode(np.frombuffer(before, np.uint8), 1), result
    )
    count = len(requests)
    inspect()
    whole = save("saveInspect", "whole.json").read_bytes()
    check("result", result, "result", 2, (59, 79), (5, 0))
    graphs = set()
    for key in ["gray", "0", "1", "2"]:
        loc("#plane").select_option(key)
        graphs.add(loc("#regionHistogram").evaluate("c=>c.toDataURL()"))
    assert len(graphs) == 4
    assert (
        save("saveProfile", "blue.json").read_bytes()
        == (folder / "result.json").read_bytes()
    )
    assert save("saveInspect", "whole-again.json").read_bytes() == whole
    loc("#profileGrid").select_option("before")
    empty()
    check("solid", a, "original", None, (12, 10), (27, 19))
    check("single", a, "original", None, (119, 79), (119, 79))
    fields.nth(0).fill("120")
    expect(loc("#saveProfile")).to_be_disabled()
    expect(loc("#regionStats")).to_be_hidden()
    fields.nth(0).fill("0")
    verify_report(
        save("saveProfile", "edge.json"), a, "original", None, (0, 79), (119, 79)
    )
    # A failed local canvas read must invalidate the old result, without
    # disabling subsequent selections or falling back to a whole-image JSON.
    page.evaluate("""() => {
      const proto = CanvasRenderingContext2D.prototype, read = proto.getImageData;
      proto.getImageData = function(x,y,w,h,...args) {
        if (w > 1) {
          proto.getImageData = read;
          throw Error("Simulated canvas read failure");
        }
        return read.call(this,x,y,w,h,...args);
      };
    }""")
    fields.nth(0).fill("1")
    expect(loc("#profileInfo")).to_contain_text("无法读取选区")
    expect(loc("#saveProfile")).to_be_disabled()
    expect(loc("#regionStats")).to_be_hidden()
    fields.nth(0).fill("0")
    expect(loc("#saveProfile")).to_be_enabled()
    assert (
        save("saveProfile", "recovered.json").read_bytes()
        == (folder / "edge.json").read_bytes()
    )
    assert len(requests) == count
    page.route(
        "**/api/render",
        lambda route: route.fulfill(status=404, json={"error": "测试失败"}),
        times=1,
    )
    loc("#inspectBase").select_option("step_input")
    expect(loc("#segmentNote")).to_contain_text("已恢复原图")
    empty()
    loc("#inspectBase").select_option("step_input")
    expect(loc("#segmentNote")).to_contain_text("第 2 步输入")
    empty()
    check("input", crop, "step_input", 2, (0, 0), (59, 79))
    page.set_viewport_size(dict(width=390, height=844))
    assert loc("#inspector").evaluate("el=>el.scrollWidth<=el.clientWidth+1")
    expect(loc("#regionStats")).to_be_visible()
    check_box(crop, (0, 0), (59, 79))
    check("mobile", crop, "step_input", 2, (5, 15), (53, 54))
    loc("#profileAxis").select_option("segment")
    empty()
    expect(loc("#saveProfile")).to_have_text("下载剖面 CSV")
    loc("#exitInspect").click()
    page.set_viewport_size(dict(width=1390, height=960))
    assert save("download", "after.png").read_bytes() == before
    assert json.loads(save("save", "recipe.json").read_text()) == recipe
    loc("#python").click()
    save("savePy", "lab.py")
    loc("#close").click()
    assert len(requests) == count + 2 and all(
        s.endswith("/api/render") for s in requests[count:]
    )
    subprocess.run(
        [sys.executable, "-I", "lab.py", "private-source.png", "replay.png"],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "replay.png").read_bytes() == before
    loc("#steps button").first.click()
    loc("#intermediate").click()
    inspect()
    check("intermediate", crop, "result", 1, (0, 25), (59, 56))
    loc("#exitInspect").click()
    loc("#field-width").fill("25")
    inspect()
    check("changed", a[:, 30:60], "result", 1, (29, 1), (0, 75))
    loc("#exitInspect").click()

    wide = np.tile(np.arange(4096, dtype=np.uint8), (1024, 1))
    upload(wide, "gray.png")
    count = len(requests)
    inspect()
    loc("#profileGrid").select_option("before")
    empty()
    page.evaluate("""() => {
      window.readSizes = [];
      const fn=CanvasRenderingContext2D.prototype.getImageData;
      CanvasRenderingContext2D.prototype.getImageData=function(x,y,w,h,...opts) {
        window.readSizes.push(4*w*h);
        return fn.call(this,x,y,w,h,...opts);
      };
    }""")
    for i, v in enumerate([4095, 1023, 0, 0]):
        fields.nth(i).fill(str(v))
    verify_report(
        save("saveProfile", "maximum.json"),
        wide,
        "original",
        None,
        (4095, 1023),
        (0, 0),
    )
    sizes = page.evaluate("readSizes.filter(n=>n>4)")
    assert sizes == [1024**2] * 16, sizes
    loc("#plane").select_option("0")
    assert sizes == page.evaluate("readSizes.filter(n=>n>4)")
    loc("#clearSegment").click()
    empty()
    loc("#exitInspect").click()
    assert len(requests) == count
    assert not errors, errors
    print(
        "Verified 16 × 1 MiB readbacks, cached plane change, no extra processing, recovery, full statistics, recipe and standalone PNG."
    )


if __name__ == "__main__":
    expect.set_options(timeout=15000)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        )
        run(browser.new_page(viewport={"width": 1390, "height": 960}), Path(tmp))
        browser.close()
        if target := os.getenv("LAB_CHECK_DIR"):
            shutil.copytree(tmp, target)
