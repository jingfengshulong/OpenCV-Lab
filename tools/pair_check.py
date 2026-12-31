"""启动 app.py 后，用 Chromium 验收双图预设、数据、错误恢复及独立脚本。"""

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


def verify(page, folder):
    errors = []
    requests = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda req: requests.append(req.url))
    page.set_default_timeout(25000)
    page.goto(URL)

    def ready():
        expect(page.locator("#download")).to_be_enabled(timeout=25000)
        expect(page.locator("#notice")).to_be_hidden()

    def preset(name):
        with page.expect_response("**/api/render"):
            page.select_option("#presets", "atlas-" + name)
        ready()

    def save(button, name):
        with page.expect_download() as dl:
            page.click("#" + button)
        dl.value.save_as(folder / name)

    def report(name):
        save("saveReport", name)
        return json.loads((folder / name).read_text(encoding="utf-8"))

    def check_export(expected):
        report_name = "独立-" + expected["1"]["op"] + ".json"
        page.click("#python")
        expect(page.locator("#command")).to_contain_text(
            "--template template.png --report features.json"
        )
        save("savePy", "lab.py")
        page.click("#close")
        subprocess.run(
            [
                sys.executable,
                "lab.py",
                "输入.png",
                "独立.png",
                "--template",
                "参考.png",
                "--report",
                report_name,
            ],
            cwd=folder,
            check=True,
        )
        assert (folder / "结果.png").read_bytes() == (folder / "独立.png").read_bytes()
        assert expected == json.loads(
            (folder / report_name).read_text(encoding="utf-8")
        )

    ready()
    preset("lines")
    expect(page.locator("#outMeta")).to_contain_text("1520 × 520")
    expect(page.locator("#metricTitle")).to_contain_text("SIFT · L2")
    page.click("#transform summary")
    assert len(page.locator("#matrix").inner_text().splitlines()) == 3
    save("source", "输入.png")
    save("saveTemplate", "参考.png")
    page.select_option("#field-model", "不估计")
    page.select_option("#field-check", "互检")
    expect(page.locator("#field-ratio")).to_be_disabled()
    expect(page.locator("#field-tolerance")).to_be_disabled()
    ready()
    assert "matrix" not in report("候选.json")["1"]
    page.select_option("#field-method", "ORB")
    ready()
    expect(page.locator("#metricTitle")).to_contain_text("ORB · Hamming")
    preset("before")
    before = report("原差异.json")["1"]["mae_gray"]
    preset("align")
    expect(page.locator("#field-view")).to_have_value("重叠叠加")
    page.select_option("#field-model", "仿射")
    expect(page.locator("#doc")).to_contain_text("estimateAffine2D")
    expect(page.locator("#nativeCall")).to_contain_text("estimateAffine2D")
    preset("after")
    page.fill("#field-ratio", "0.79")
    ready()
    expected = report("数据.json")
    assert expected["1"]["params"]["ratio"] == 0.79
    assert expected["1"]["mae_gray"] < before
    save("download", "结果.png")
    save("save", "配方.json")
    check_export(expected)
    page.set_input_files("#json", folder / "配方.json")
    expect(page.locator("#notice")).to_contain_text("请上传参考图", timeout=20000)
    expect(page.locator("#download")).to_be_disabled()
    page.set_input_files(
        "#templateFile",
        dict(
            name="blank.png",
            mimeType="image/png",
            buffer=cv2.imencode(".png", np.zeros((200, 300), np.uint8))[1].tobytes(),
        ),
    )
    expect(page.locator("#notice")).to_contain_text("关键点不足", timeout=20000)
    expect(page.locator("#metrics")).to_be_hidden()
    page.set_input_files("#templateFile", folder / "参考.png")
    expect(page.locator("#templateName")).to_contain_text("参考.png")
    ready()
    save("download", "恢复.png")
    assert (folder / "结果.png").read_bytes() == (folder / "恢复.png").read_bytes()
    page.reload()
    page.click("#resume")
    expect(page.locator("#title")).to_have_text("特征配准")
    ready()
    assert report("刷新.json") == expected
    # 两张自行合成的图分别有 3/4 和 1/4 红色，尺寸与空间排布均不同。
    page.fill("#search", "compareHist")
    page.locator("#library button").first.click()
    expect(page.locator("#title")).to_have_text("双图直方图比较")
    ready()
    for button, name, shape in [
        ("upload", "输入.png", (120, 160)),
        ("pickTemplate", "参考.png", (80, 56)),
    ]:
        image = np.full((*shape, 3), (0, 255, 0), np.uint8)
        if button == "upload":
            image[:, :120] = (0, 0, 255)
        else:
            image[:20] = (0, 0, 255)
        (folder / name).write_bytes(cv2.imencode(".png", image)[1].tobytes())
        with page.expect_file_chooser() as chooser:
            page.click("#" + button)
        with page.expect_response("**/api/render"):
            chooser.value.set_files(folder / name)
        ready()
    expect(page.locator("#metricGrid")).to_contain_text("50.0%")
    expect(page.locator("#metricGrid")).to_contain_text("0.3660")
    page.select_option("#field-space", "灰度")
    page.fill("#field-bins", "2")
    page.select_option("#field-view", "重合区域")
    ready()
    actual = report("分布.json")
    assert actual["1"]["params"] == dict(space="灰度", bins=2, view="重合区域")
    save("download", "结果.png")
    pixels = cv2.imdecode(
        np.frombuffer((folder / "结果.png").read_bytes(), np.uint8), -1
    )
    assert pixels.shape == (120, 160)
    assert (pixels[:, :120] == 85).all() and (pixels[:, 120:] == 255).all()
    check_export(actual)
    print("双图直方图比较：不同尺寸导入、交集和距离、调参、独立脚本 PNG 与报告通过")
    assert not errors, errors
    assert all(r.startswith((URL, "data:", "blob:")) for r in requests)
    print(
        f"双图 4 份配方、指标、禁用无关参数、报告与 PNG 复现、空参考拦截、重传和刷新通过。灰度 MAE {before:.3f} → {expected['1']['mae_gray']:.3f}"
    )


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as folder:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        verify(browser.new_page(viewport={"width": 1440, "height": 860}), Path(folder))
        browser.close()
