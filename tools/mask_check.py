"""服务启动后，通过 Chromium 的真实指针和文件入口复验掩码、裁切及下载。"""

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


def verify(t, folder):
    errors = []
    requests = []
    t.on("pageerror", lambda exc: errors.append(str(exc)))
    t.on("request", lambda req: requests.append(req.url))
    t.set_default_timeout(30000)
    t.goto(URL)

    def ready():
        expect(t.locator("#download")).to_be_enabled(timeout=30000)
        expect(t.locator("#notice")).to_be_hidden()

    def choose(query, op, add=False):
        t.fill("#search", query)
        action = "append" if add else "choose"
        t.locator(f'[data-library-focus="{action}:{op}"]').click()
        ready()

    def save(button, name):
        with t.expect_download() as dl:
            t.click("#" + button)
        dl.value.save_as(folder / name)
        return (folder / name).read_bytes()

    def coords(u, v):
        box = t.locator("#paintPad").bounding_box()
        return box["x"] + box["width"] * u, box["y"] + box["height"] * v

    def drag(start, end):
        t.mouse.move(*coords(*start))
        t.mouse.down()
        t.mouse.move(*coords(*end), steps=10)
        t.mouse.up()

    def check_cli(with_reference=False):
        image = save("download", "结果.png")
        mask = save("saveMask", "本步.png")
        save("source", "原图.png")
        if with_reference:
            save("saveTemplate", "参考.png")
        expected = json.loads(save("saveReport", "网页.json"))
        t.click("#python")
        expect(t.locator("#command")).to_contain_text("--mask mask.png")
        save("savePy", "lab.py")
        t.click("#close")
        with tempfile.TemporaryDirectory(dir=folder) as out:
            cmd = [
                sys.executable,
                "lab.py",
                "原图.png",
                Path(out) / "输出.png",
                "--mask",
                Path(out) / "mask.png",
                "--report",
                Path(out) / "report.json",
            ]
            if with_reference:
                cmd.extend(["--template", "参考.png"])
            subprocess.run(cmd, cwd=folder, check=True)
            assert image == (Path(out) / "输出.png").read_bytes()
            assert mask == (Path(out) / "mask.png").read_bytes()
            assert expected == json.loads(
                (Path(out) / "report.json").read_text(encoding="utf-8")
            )
        return image, cv2.imdecode(np.frombuffer(mask, np.uint8), -1)

    ready()
    # 独立合成输入，编辑第二步的 320 × 220 像素中间图。
    src = np.full((440, 640, 3), [76, 63, 52], np.uint8)
    cv2.rectangle(src, (100, 80), (560, 360), (188, 157, 24), -1)
    t.set_input_files(
        "#file",
        dict(
            name="试件 01.png",
            mimeType="image/png",
            buffer=cv2.imencode(".png", src)[1].tobytes(),
        ),
    )
    expect(t.locator("#name")).to_have_text("试件 01.png")
    ready()
    choose("cv2.resize", "resize")
    t.fill("#field-percent", "50")
    ready()
    choose("手绘选区", "paint_mask", True)
    t.click("#drawMarks")
    expect(t.locator("#paintSize")).to_contain_text("320 × 220", timeout=20000)
    t.click("#clearPaint")
    t.click("#poly")
    for p in [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]:
        t.mouse.click(*coords(*p))
    t.click("#closePoly")
    t.click("#vertex")
    drag((0.2, 0.2), (0.1, 0.2))
    t.click("#brush")
    t.click('#classes button[data-id="0"]')
    drag((0.46, 0.5), (0.56, 0.5))
    t.click("#undoPaint")
    expect(t.locator("#strokeCount")).to_contain_text("1 / 100")
    t.click("#redoPaint")
    t.click("#trialMask")
    expect(t.locator("#paintStatus")).to_contain_text("实际掩码 ·", timeout=30000)
    t.click("#applyPaint")
    ready()
    first = save("saveMask", "正选.png")
    m = cv2.imdecode(np.frombuffer(first, np.uint8), -1)
    assert m.shape == (220, 320) and m[110, 160] == 0 and m[66, 49] == 255
    assert first == save("download", "二值.png")
    t.select_option("#field-invert", "反选")
    ready()
    assert np.array_equal(
        cv2.imdecode(np.frombuffer(save("saveMask", "反选.png"), np.uint8), -1), 255 - m
    )
    t.select_option("#field-invert", "正常")
    t.fill("#field-edge", "2")
    t.select_option("#field-output", "紧裁透明")
    ready()
    expect(t.locator("#outMeta")).to_contain_text("BGRA")
    image, mask = check_cli()
    assert np.count_nonzero(mask) > np.count_nonzero(m)
    out = cv2.imdecode(np.frombuffer(image, np.uint8), -1)
    x, y, w, h = cv2.boundingRect(mask)
    assert (
        x < 40
        and out.shape == (h, w, 4)
        and np.array_equal(mask[y : y + h, x : x + w], out[:, :, 3])
    )
    saved = json.loads(save("save", "标注.json"))
    assert len(saved["steps"][1]["params"]["marks"]) == 2
    t.click("#reset")
    ready()
    t.set_input_files("#json", folder / "标注.json")
    expect(t.locator("#field-output")).to_have_value("紧裁透明")
    ready()
    assert image == save("download", "重载.png")
    t.locator("#steps button").first.click()
    t.click("#intermediate")
    ready()
    expect(t.locator("#outMeta")).to_contain_text("320 × 220")
    t.click("#final")
    ready()
    print(
        "上传、缩放后画多边形、移动顶点、笔刷挖孔、撤销重做、实际叠加、反选、扩边、裁切、脚本与配方回读通过"
    )
    for key in ["shell-key", "flange-edges", "flange-water", "damage-fix", "shell-cut"]:
        with t.expect_response("**/api/render"):
            t.select_option("#presets", key)
        ready()
    t.click("#drawMarks")
    expect(t.locator("#paintDialog")).to_be_visible()
    for cls, pt in [
        (1, (0.49, 0.52)),
        (0, (0.15, 0.4)),
        (2, (0.22, 0.52)),
        (3, (0.54, 0.47)),
    ]:
        t.click(f'#classes button[data-id="{cls}"]')
        t.mouse.click(*coords(*pt))
    t.click("#applyPaint")
    t.fill("#field-iterations", "1")
    ready()
    _, cut = check_cli()
    assert cut.shape == (520, 680) and cut[270, 333] == 255 and cut[208, 102] == 0
    t.click("#drawMarks")
    t.click("#clearPaint")
    t.click("#trialMask")
    expect(t.locator("#paintStatus")).to_contain_text("前景与背景", timeout=20000)
    t.click("#cancelPaint")
    ready()
    print(
        "5 份新预设、四类种子、GrabCut 调参、失败提示和取消通过。独立脚本输出 PNG、掩码逐字节一致，JSON 解析后相同。"
    )
    # 单独导入灰度图和掩码。阈值相等的第一列组不参与直方图统计。
    src = np.repeat(np.tile(np.uint8([245, 40, 80, 80, 120]), (96, 1)), 32, axis=1)
    ref = np.where(src == 245, 127, 255).astype(np.uint8)
    t.fill("#search", "选区均衡")
    expect(t.locator("#library>div")).to_have_count(4)
    t.locator("#library>div button").filter(has_text="参考掩码合成").click()
    t.select_option("#field-combine", "仅参考")
    t.select_option("#field-output", "选区均衡")
    for button, name, pixels in [
        ("upload", "低对比度.png", src),
        ("pickTemplate", "选区.png", ref),
    ]:
        with t.expect_file_chooser() as chooser:
            t.click("#" + button)
        chooser.value.set_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", pixels)[1].tobytes(),
            )
        )
        expect(
            t.locator("#name" if button == "upload" else "#templateName")
        ).to_contain_text(name)
    ready()
    expect(t.locator("#metricTitle")).to_contain_text("选区均衡 · 灰度")
    expect(t.locator("#metricGrid")).to_contain_text("95.5, 47.5")
    expect(t.locator("#metricGrid")).to_contain_text("上、右、下")
    expect(t.locator("#metricGrid")).to_contain_text("100.0%")
    expect(t.locator("#metricGrid")).to_contain_text("80.0%")
    expect(t.locator("#metricGrid")).to_contain_text("40–120")
    expect(t.locator("#metricGrid")).to_contain_text("0–255")
    image, mask = check_cli(with_reference=True)
    report = json.loads((folder / "网页.json").read_text(encoding="utf-8"))["1"]
    assert report["touching_edges"] == ["top", "right", "bottom"]
    expected = np.repeat(
        np.tile(np.uint8([245, 0, 170, 170, 255]), (96, 1)), 32, axis=1
    )
    assert np.array_equal(mask, np.uint8(ref > 127) * 255)
    assert np.array_equal(cv2.imdecode(np.frombuffer(image, np.uint8), -1), expected)
    save("save", "均衡配方.json")
    t.fill("#field-threshold", "255")
    ready()
    expect(t.locator("#metricNote")).to_contain_text("空掩码")
    expect(t.locator("#metricGrid strong").filter(has_text="—")).to_have_count(4)
    empty = json.loads(save("saveReport", "空选区.json"))["1"]
    expect(t.locator("#metricGrid")).not_to_contain_text("触及输入图边界")
    assert empty["touching_edges"] == []
    print("触边方向与独立脚本一致，空选区清除提示")
    assert empty["centroid"] is None and empty["bbox_fill"] is None
    print("选区质心 95.5, 47.5、外接框填充率 100%、全图占比 80%、空掩码空值通过")
    assert save("download", "空选区.png") == save("source", "未改动.png")
    t.set_input_files("#json", folder / "均衡配方.json")
    expect(t.locator("#notice")).to_contain_text("参考掩码")
    t.set_input_files("#templateFile", folder / "参考.png")
    expect(t.locator("#templateName")).to_contain_text("参考.png")
    ready()
    assert image == save("download", "恢复均衡.png")
    print(
        "选区均衡通过：文件选择器导入主图和掩码、背景隔离、空选区、重载、脚本 PNG 和独立掩码逐字节一致、JSON 一致"
    )
    assert not errors, errors
    assert all(r.startswith((URL, "data:", "blob:")) for r in requests)


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as folder:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        verify(browser.new_page(viewport={"width": 1440, "height": 900}), Path(folder))
        browser.close()
