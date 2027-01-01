"""先 python app.py，再在项目根目录运行 python tools/browser_check.py。"""

import base64
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

URL = os.getenv("LAB_URL", "http://127.0.0.1:8765").rstrip("/") + "/"


def verify(tab, folder):
    seen = []
    errors = []
    tab.on("pageerror", lambda exc: errors.append(str(exc)))
    tab.on("request", lambda req: seen.append(req.url))
    tab.set_default_timeout(15000)
    with tab.expect_response(
        lambda r: r.url == URL + "api/init" and r.ok
    ) as initialization:
        tab.goto(URL)
    expected_ops = initialization.value.json()["ops"]

    def ready():
        expect(tab.locator("#download")).to_be_enabled(timeout=30000)
        expect(tab.locator("#notice")).to_be_hidden()

    def get(button, name):
        with tab.expect_download() as dl:
            tab.click(button)
        dl.value.save_as(folder / name)

    ready()
    get("#source", "原图.png")
    raw = (folder / "原图.png").read_bytes()
    original = cv2.imdecode(np.frombuffer(raw, np.uint8), -1)
    # 注入有意的响应延迟，确保多次更新发生在请求尚未返回时。
    calls = []

    def delay(route):
        calls.append(route.request.post_data_json)
        resp = route.fetch()
        time.sleep(0.22)
        route.fulfill(response=resp)

    tab.route("**/api/render", delay)
    with tab.expect_request("**/api/render"):
        tab.fill("#field-high", "230")
    tab.locator("#params input[type=range]").nth(1).evaluate("""e=>{
        for(let i=201;i<=300;i++){e.value=i;e.dispatchEvent(new Event('input'))}
    }""")
    ready()
    expect(tab.locator("#script")).to_contain_text("high=300")
    assert len(calls) == 2 and calls[-1]["recipe"]["steps"][0]["params"]["high"] == 300
    print("快速调参：101 次输入，渲染请求", len(calls), "末值 300")
    tab.unroute("**/api/render", delay)
    tab.fill("#field-low", "450")
    expect(tab.locator("#notice")).to_contain_text("高阈值")
    expect(tab.locator("#download")).to_be_disabled()
    tab.click("#reset")
    ready()
    tab.click("#plus")
    tab.click("#fit")
    tab.click("#solo")
    expect(tab.locator("#before")).to_be_hidden()
    tab.click("#solo")
    tab.select_option("#filter", label="滤波与增强")
    tab.fill("#search", "GaussianBlur")
    tab.locator("#library button").first.click()
    tab.fill("#field-k", "6")
    expect(tab.locator("#notice")).to_be_visible()
    tab.fill("#field-k", "7")
    ready()
    tab.fill("#search", "")
    tab.select_option("#filter", "")
    tab.get_by_role("button", name="追加 Canny 边缘", exact=True).click()
    tab.click("#left")
    tab.click("#enable")
    tab.click("#right")
    tab.click("#enable")
    tab.select_option("#field-norm", "L1")
    tab.locator("#steps button").first.click()
    tab.click("#intermediate")
    ready()
    get("#download", "middle.png")
    assert np.array_equal(
        cv2.imread(str(folder / "middle.png")), cv2.GaussianBlur(original, (7, 7), 2)
    )
    tab.click("#final")
    ready()
    get("#save", "recipe.json")
    tab.click("#remove")
    expect(tab.locator("#steps button")).to_have_count(1)
    tab.set_input_files("#json", folder / "recipe.json")
    expect(tab.locator("#steps button")).to_have_count(2)
    ready()
    tab.set_input_files(
        "#json", {"name": "bad.json", "mimeType": "application/json", "buffer": b"{}"}
    )
    expect(tab.locator("#notice")).to_contain_text("载入失败")
    expect(tab.locator("#steps button")).to_have_count(2)
    for key, n in [("rectify", 4), ("red", 3), ("shape", 5)]:
        tab.select_option("#presets", key)
        expect(tab.locator("#steps button")).to_have_count(n)
        ready()
    data = cv2.imencode(".png", cv2.resize(original, (720, 510)))[1].tobytes()
    (folder / "上传.png").write_bytes(data)
    tab.set_input_files("#file", folder / "上传.png")
    expect(tab.locator("#inMeta")).to_contain_text("720 × 510")
    ready()
    tab.evaluate(
        """b=>{
      const dt=new DataTransfer();
      const bytes=Uint8Array.from(atob(b),c=>c.charCodeAt(0));
      dt.items.add(new File([bytes],"拖入.png",{type:"image/png"}));
      window.dispatchEvent(new DragEvent("drop",{dataTransfer:dt}));
    }""",
        base64.b64encode(data).decode(),
    )
    expect(tab.locator("#name")).to_have_text("拖入.png")
    ready()
    get("#download", "browser.png")
    tab.click("#python")
    get("#savePy", "lab.py")
    tab.click("#close")
    subprocess.run(
        [sys.executable, "lab.py", "上传.png", "cli.png"], check=True, cwd=folder
    )
    assert (folder / "browser.png").read_bytes() == (folder / "cli.png").read_bytes()
    tab.select_option("#samples", "sample")
    expect(tab.locator("#name")).to_have_text("海岬灯塔.png")
    ready()
    for _ in range(4):
        tab.click("#remove")
    ready()
    buttons = tab.locator("#library>div button:first-child")
    expected_ids = {o["id"] for o in expected_ops}
    actual_ids = buttons.evaluate_all(
        """els => els.map(b => b.dataset.libraryFocus.split(":")[1])"""
    )
    assert len(actual_ids) == len(set(actual_ids)) == len(expected_ids)
    assert set(actual_ids) == expected_ids
    expected_added = {o["id"] for o in expected_ops if o["added"]}
    verified_added = set()
    for i, op_id in enumerate(actual_ids):
        button = tab.locator(f'[data-library-focus="choose:{op_id}"]')
        button.click()
        calibrated = tab.locator("#calibrationFile").count() != 0
        if calibrated:
            tab.select_option("#samples", "lens_grid")
            expect(tab.locator("#inMeta")).to_contain_text("640 × 480")
            get("#source", "网格.png")
        extra = []
        if tab.locator("#templateTools").is_visible():
            extra = ["--template", "原图.png"]
            second = (
                original
                if tab.locator("#title").inner_text() != "外部模板匹配"
                else original[100:245, 610:740]
            )
            tab.set_input_files(
                "#templateFile",
                {
                    "name": f"patch-{i}.png",
                    "mimeType": "image/png",
                    "buffer": cv2.imencode(".png", second)[1].tobytes(),
                },
            )
            expect(tab.locator("#templateName")).to_contain_text(
                f"patch-{i}.png · {second.shape[1]} × {second.shape[0]}"
            )
        ready()
        expect(tab.locator("#snippet")).to_contain_text("a = ")
        if button.locator(".newOp").count():
            print("核对", i + 1, tab.locator("#title").inner_text())
            get("#download", "preview.png")
            tab.click("#python")
            get("#savePy", "exported.py")
            tab.click("#close")
            subprocess.run(
                [
                    sys.executable,
                    "exported.py",
                    "网格.png" if calibrated else "原图.png",
                    "independent.png",
                    *extra,
                ],
                cwd=folder,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            assert (folder / "independent.png").read_bytes() == (
                folder / "preview.png"
            ).read_bytes(), tab.locator("#title").inner_text()
            verified_added.add(op_id)
        assert tab.locator("#after").evaluate(
            "img=>img.decode().then(()=>img.naturalWidth>0)"
        )
        if calibrated:
            tab.select_option("#samples", "sample")
            expect(tab.locator("#inMeta")).to_contain_text("1000 ×")
    assert verified_added == expected_added, (verified_added, expected_added)
    print(
        f"浏览器执行 {len(actual_ids)} 个默认算子，{len(verified_added)} 个新增算子逐一下载脚本重跑，PNG 字节一致"
    )
    assert not errors, errors
    assert all(u.startswith((URL, "data:", "blob:")) for u in seen)
    for width, height in [(1366, 768), (1024, 768), (390, 844)]:
        tab.set_viewport_size({"width": width, "height": height})
        tab.wait_for_timeout(220)
        dims = tab.evaluate(
            """()=>[document.body.scrollWidth, ...[...document.querySelectorAll('.view')].map(v=>v.clientHeight)]"""
        )
        assert dims[0] <= width and min(dims[1:]) >= 60, (width, dims)
    print(
        "导入、拖放、参数、重排、中间图、配方、脚本、布局通过；PNG 字节一致，未见外部请求或 JS 异常。"
    )


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as folder:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        )
        print("Chromium", browser.version)
        verify(browser.new_page(viewport={"width": 1440, "height": 860}), Path(folder))
        browser.close()
