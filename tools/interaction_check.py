"""在已运行的本地服务上实测选区、透视点、统计、外部输入和导出。"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

URL = "http://127.0.0.1:8765/"


def test_interactions(t, folder):
    errors = []
    t.on("pageerror", lambda exc: errors.append(str(exc)))
    t.on(
        "request",
        lambda r: (
            errors.append(r.url)
            if not r.url.startswith((URL, "data:", "blob:"))
            else None
        ),
    )
    t.set_default_timeout(15000)
    t.goto(URL)

    def ready():
        expect(t.locator("#download")).to_be_enabled(timeout=15000)
        expect(t.locator("#notice")).to_be_hidden()

    def choose(text, op, add=False):
        t.fill("#search", text)
        action = "append" if add else "choose"
        t.locator(f'[data-library-focus="{action}:{op}"]').click()

    def get(selector, name):
        with t.expect_download() as d:
            t.click(selector)
        d.value.save_as(folder / name)

    def draw(selector, start, end):
        r = t.locator(selector).bounding_box()

        def xy(x, y):
            return r["x"] + x * r["width"], r["y"] + y * r["height"]

        t.mouse.move(*xy(*start))
        t.mouse.down()
        t.mouse.move(*xy(*end), steps=6)
        t.mouse.up()

    def edit():
        t.click("#editGeo")
        t.wait_for_selector("#geoCanvas")

    def fields():
        return t.locator("#geoNumbers input").evaluate_all(
            "els=>els.map(e=>e.valueAsNumber)"
        )

    def output():
        get("#download", "ui.png")
        return cv2.imdecode(
            np.frombuffer((folder / "ui.png").read_bytes(), np.uint8), -1
        )

    def compare_cli(extra=None):
        t.click("#python")
        get("#savePy", "lab.py")
        t.click("#close")
        cmd = [sys.executable, "lab.py", "原图.png", "out.png"]
        subprocess.run(cmd + (extra or []), check=True, cwd=folder)
        assert (folder / "out.png").read_bytes() == (folder / "ui.png").read_bytes()

    ready()
    get("#source", "原图.png")
    orig = cv2.imdecode(np.frombuffer((folder / "原图.png").read_bytes(), np.uint8), -1)
    choose("resize", "resize")
    t.fill("#field-percent", "61")
    choose("裁剪 ROI", "crop", True)
    ready()
    edit()
    expect(t.locator("#geoSize")).to_contain_text("610 × 488")
    start = fields()
    draw("#geoCanvas", (0.16, 0.18), (0.74, 0.86))
    drawn = fields()
    assert np.allclose(drawn, [98, 88, 451, 420], atol=2), drawn
    t.click("#geoUndo")
    assert fields() == start
    draw("#geoCanvas", (0.16, 0.18), (0.74, 0.86))
    t.locator("#geoNumbers input").first.fill("103")
    x, y, r, b = fields()
    assert x == 103
    t.click("#geoApply")
    ready()
    expected = cv2.resize(orig, (610, 488), interpolation=cv2.INTER_AREA)[y:b, x:r]
    assert np.array_equal(output(), expected)
    compare_cli()
    t.click("#undo")
    ready()
    expect(t.locator("#field-x")).to_have_value("55")
    t.click("#redo")
    ready()
    assert np.array_equal(output(), expected)
    t.click("#intermediate")
    ready()
    t.locator("#after").hover()
    expect(t.locator("#pixel")).to_contain_text("RGB")
    t.click("#compare")
    expect(t.locator("#compareNote")).to_contain_text("尺寸不同")
    t.select_option("#plane", "0")
    summary = t.locator("#charts section p").last.inner_text()
    assert f"{expected[:, :, 2].mean():.1f}" in summary, summary
    draw("#wipe", (0.5, 0.5), (0.75, 0.5))
    assert abs(int(t.input_value("#split")) - 75) <= 1
    expect(t.locator("#probe-after")).to_contain_text("RGB")
    t.click("#exitInspect")
    print(
        "中间图框选、像素编辑、回退撤销、逐像素裁剪、探针、红通道均值和跨尺寸擦拭通过"
    )
    t.click("#final")
    t.click("#remove")
    choose("四点透视", "perspective")
    ready()
    edit()
    canvas = t.locator("#geoCanvas")
    box = canvas.bounding_box()
    for u, v in [(0.20, 0.12), (0.78, 0.12), (0.85, 0.9), (0.16, 0.87)]:
        t.mouse.click(box["x"] + box["width"] * u, box["y"] + box["height"] * v)
    coords = fields()
    assert np.allclose(coords, [200, 96, 780, 96, 850, 720, 160, 696], atol=3), coords
    draw("#geoCanvas", (0.2, 0.12), (0.27, 0.15))
    assert abs(fields()[0] - 270) < 3
    t.click("#geoUndo")
    assert fields() == coords
    t.click("#geoApply")
    ready()
    output()
    compare_cli()
    print("四点点击、拖动与回退、导出重跑通过")
    for name, op in [("同图模板匹配", "template"), ("GrabCut 主体提取", "grabcut")]:
        choose(name, op)
        edit()
        draw("#geoCanvas", (0.53, 0.05), (0.78, 0.72))
        t.click("#geoApply")
        ready()
        output()
        compare_cli()
    print("同图模板及 GrabCut 实际框选、导出重跑通过")
    # 上传一个含透明通道的源图，模板为独立 16 位文件。
    small = cv2.resize(orig, (640, 512))
    bgra = cv2.cvtColor(small, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = 75
    (folder / "原图.png").write_bytes(cv2.imencode(".png", bgra)[1].tobytes())
    patch = small[110:205, 390:474].astype(np.uint16) * 257
    (folder / "模板.png").write_bytes(cv2.imencode(".png", patch)[1].tobytes())
    choose("外部模板匹配", "external_match")
    expect(t.locator("#notice")).to_contain_text("请重新导入外部模板", timeout=15000)
    t.set_input_files("#file", folder / "原图.png")
    expect(t.locator("#inMeta")).to_contain_text("640 × 512")
    t.set_input_files("#templateFile", folder / "模板.png")
    expect(t.locator("#templateName")).to_contain_text("84 × 95")
    ready()
    result = output()
    assert result[110, 390].tolist() == [36, 27, 255]
    compare_cli(["--template", "模板.png"])
    get("#save", "recipe.json")
    data = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
    assert data["steps"][0]["params"]["ref"] == "template.png"
    assert "token" not in data and "data:image" not in str(data)
    t.reload()
    t.click("#resume")
    expect(t.locator("#name")).to_have_text("原图.png")
    ready()
    assert np.array_equal(result, output())
    t.set_input_files("#json", folder / "recipe.json")
    expect(t.locator("#notice")).to_contain_text("请重新导入外部模板")
    expect(t.locator("#download")).to_be_disabled()
    t.set_input_files("#templateFile", folder / "模板.png")
    ready()
    assert np.array_equal(result, output())
    assert not errors, errors
    print("独立 16 位模板、RGBA 上传、缺模板拦截、刷新恢复、配方回读和命令行结果一致")


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as root:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        test_interactions(
            browser.new_page(viewport={"width": 1440, "height": 870}), Path(root)
        )
        browser.close()
