"""在真实 Chromium 中验证对照、参数扫描、剪贴板、过期响应及应用结果。"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = os.environ.get("LAB_URL", "http://127.0.0.1:8765").rstrip("/") + "/"


def verify(page, folder):
    errors = []
    seen = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda req: seen.append(req.url))
    page.set_default_timeout(15000)
    page.goto(URL)

    def ready():
        expect(page.locator("#download")).to_be_enabled(timeout=15000)
        expect(page.locator("#notice")).to_be_hidden()

    def get(selector, name):
        with page.expect_download() as dl:
            page.click(selector)
        dl.value.save_as(folder / name)
        return (folder / name).read_bytes()

    def choose(query, op, append=False):
        page.fill("#search", query)
        action = "append" if append else "choose"
        page.locator(f'[data-library-focus="{action}:{op}"]').click()
        ready()

    def pin(count):
        page.click("#pin")
        expect(page.locator("#board")).to_have_text("对照 " + str(count))

    def copy(selector):
        page.click(selector)
        expect(page.locator(selector)).to_have_text("已复制")
        return page.evaluate("navigator.clipboard.readText()")

    def cli(code):
        (folder / "verify.py").write_text(code, encoding="utf-8")
        subprocess.run(
            [sys.executable, "verify.py", "input.png", "out.png"],
            check=True,
            cwd=folder,
            stdout=subprocess.DEVNULL,
        )
        return (folder / "out.png").read_bytes()

    ready()
    get("#source", "input.png")
    before = get("#download", "original.png")
    pin(1)
    # 原图 + 旧快照 + 仍在计算的当前配置。先打开面板，再送达当前配置的真实响应。
    holds = []

    def await_response():
        # 请求发出和 route.fetch() 返回是两个事件，慢机需等后者。
        deadline = time.monotonic() + 15
        while not holds and time.monotonic() < deadline:
            page.wait_for_timeout(30)
        assert holds, "等待实际 API 响应超时"

    def wait_one(route):
        holds.append((route, route.fetch()))

    page.route("**/api/render", wait_one, times=1)
    with page.expect_request("**/api/render"):
        page.fill("#field-high", "292")
    page.click("#board")
    expect(page.locator(".stored")).to_have_count(1)
    await_response()
    route, response = holds.pop()
    route.fulfill(response=response)
    expect(page.locator(".live")).to_contain_text("292")
    page.click("#exitBoard")
    ready()
    pin(2)
    choose("GaussianBlur", "gaussian")
    page.fill("#field-k", "13")
    ready()
    blur = get("#download", "blur.png")
    pin(3)
    page.click("#board")
    expect(page.locator(".stored")).to_have_count(3)
    page.locator(".stored .readCode").first.click()
    expect(page.locator("#variantSteps")).to_contain_text("cv2.Canny")
    script = copy("#copyVariant")
    assert "high=145" in script and cli(script) == before
    page.click("#exitInfo")
    page.locator(".stored .restore").first.click()
    ready()
    assert get("#download", "restored.png") == before
    expect(page.locator("#field-high")).to_have_value("145")
    page.click("#board")
    page.locator(".stored .restore").nth(2).click()
    ready()
    assert get("#download", "blur_again.png") == blur
    print("三组快照、异步补入当前配置、跨算法恢复和快照脚本一致")
    choose("灰度化", "grayscale", True)
    page.locator("#steps button").first.click()
    page.click("#intermediate")
    ready()
    pin(4)
    expect(page.locator("#pin")).to_be_disabled()
    page.click("#board")
    page.locator(".stored .readCode").last.click()
    preview_code = page.locator("#variantScript").text_content()
    assert "def grayscale" not in preview_code
    assert cli(preview_code) == blur
    page.click("#exitInfo")
    page.locator(".stored .unpin").last.click()
    page.click("#exitBoard")
    page.click("#final")
    page.locator("#steps button").nth(1).click()
    ready()
    gray = get("#download", "gray.png")
    assert cli(copy("#copyPipeline")) == gray
    assert json.loads(copy("#copyRecipe"))["steps"][1]["op"] == "grayscale"
    (folder / "input.png").write_bytes(blur)
    assert cli(copy("#copyStep")) == gray
    expect(page.locator("#nativeCall")).to_contain_text("cv2.cvtColor")
    expect(page.locator("#types")).to_contain_text("BGR → 灰度计算")
    page.click("#remove")
    ready()
    print("快照上限和删除、中间图对应脚本、一键复制本步与整链脚本、配方通过")
    page.click("#scan")
    for value in ["3,4,7", "3,3,5", "3,5", "3,5,7,9,11,13,15", "3,5,55", "3,abc,7"]:
        page.fill("#values", value)
        page.click("#startScan")
        expect(page.locator(".trial")).to_have_count(0)
        assert page.inner_text("#feedback")
    page.fill("#values", "3, 7, 13, 17, 21, 31")
    page.click("#startScan")
    expect(page.locator(".trial")).to_have_count(6, timeout=20000)
    page.locator(".trial .keepTrial").first.click()
    page.locator(".trial .restore").nth(2).click()
    ready()
    assert get("#download", "sweep.png") == blur
    expect(page.locator("#field-k")).to_have_value("13")
    page.click("#scan")
    page.select_option("#variable", "sigma")
    page.fill("#values", "0.5,1.5,3.5")
    page.click("#startScan")
    expect(page.locator(".trial")).to_have_count(3, timeout=15000)
    page.locator(".trial .restore").nth(1).click()
    ready()
    expect(page.locator("#field-sigma")).to_have_value("1.5")
    choose("Canny", "canny")
    page.click("#scan")
    page.fill("#values", "25,55,200")
    page.click("#startScan")
    expect(page.locator(".failed")).to_contain_text("高阈值")
    expect(page.locator(".trial")).to_have_count(2)
    print(
        "3/6 组扫描、整数奇数步长、浮点、重复值、非法范围、单项错误隔离和应用后重算通过"
    )
    page.route("**/api/render", wait_one, times=1)
    page.fill("#values", "12,40,96")
    with page.expect_request("**/api/render"):
        page.click("#startScan")
    page.click("#stopScan")
    await_response()
    expect(page.locator("#feedback")).to_contain_text("已停止")
    page.fill("#values", "31,71,91")
    page.click("#startScan")
    expect(page.locator(".trial")).to_have_count(3, timeout=15000)
    route, response = holds.pop()
    route.fulfill(response=response)
    page.wait_for_timeout(250)
    expect(page.locator(".trial")).to_have_count(3)
    expect(page.locator(".trial h3").first).to_contain_text("31")
    page.locator(".trial .restore").last.click()
    ready()
    expect(page.locator("#field-low")).to_have_value("91")
    baseline = get("#download", "before_grid.png")
    get("#source", "input.png")
    page.click("#scan")
    expect(page.locator("#variable2")).to_have_value("")
    assert "low" not in page.locator("#variable2 option").evaluate_all(
        "opts => opts.map(o => o.value)"
    )
    page.select_option("#variable2", "high")
    page.fill("#values", "40, 100, 130")
    page.fill("#values2", "80, 150, 220")
    renders = seen.count(URL + "api/render")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("最多比较 6 组")
    assert seen.count(URL + "api/render") == renders

    # 编辑第二轴会终止未完成的一轮；其后迟到的真实响应不能添加过期卡。
    page.fill("#values", "30, 60")
    page.route("**/api/render", wait_one, times=1)
    with page.expect_request("**/api/render"):
        page.click("#startScan")
    await_response()
    page.fill("#values2", "90, 160")
    expect(page.locator("#stopScan")).to_be_disabled()
    route, response = holds.pop()
    route.fulfill(response=response)
    page.wait_for_timeout(150)
    expect(page.locator("#variants section")).to_have_count(0)
    assert seen.count(URL + "api/render") == renders + 1

    page.fill("#values", "40, 100")
    page.fill("#values2", "80, 150, 220")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("5 / 6 组有效", timeout=20000)
    titles = [
        f"低阈值 = {low} · 高阈值 = {high}"
        for low in (40, 100)
        for high in (80, 150, 220)
    ]
    assert page.locator("#variants h3").all_text_contents() == titles
    expect(page.locator("#scanMetric")).to_be_disabled()
    expect(page.locator(".trial .measurement").first).to_have_text("无数值报告")
    grid = json.loads(get("#saveTable", "no-metric-grid.json"))
    assert grid["axes"] == ["low", "high"] and grid["metric"] is None
    assert [row["parameters"] for row in grid["results"]] == [
        {"low": low, "high": high} for low in (40, 100) for high in (80, 150, 220)
    ]
    for i, row in enumerate(grid["results"]):
        assert row["measurement"] == ("error" if i == 3 else "no-metric")
        assert row["value"] is None and row["measurements"] == []
        if i == 3:
            assert row["status"] == "error" and "高阈值须大于低阈值" in row["error"]
        else:
            assert row["status"] == "ok" and row["ms"] >= 0
    expect(page.locator(".failed h3")).to_have_text(titles[3])
    expect(page.locator(".failed")).to_contain_text("高阈值须大于低阈值")
    expect(page.locator(".failed .restore")).to_have_count(0)
    page.locator(".trial .readCode").last.click()
    script = page.locator("#variantScript").text_content()
    expected = cli(script)
    page.click("#exitInfo")
    page.locator(".trial .restore").last.click()
    ready()
    assert expected == get("#download", "grid.png") != baseline
    expect(page.locator("#field-low")).to_have_value("100")
    expect(page.locator("#field-high")).to_have_value("220")
    assert cli(copy("#copyPipeline")) == expected
    page.click("#undo")
    ready()
    expect(page.locator("#field-low")).to_have_value("91")
    expect(page.locator("#field-high")).to_have_value("145")
    assert get("#download", "undo_grid.png") == baseline
    choose("fastNlMeansDenoising", "nlmeans")
    page.click("#scan")
    expect(page.locator("#variable2")).to_be_disabled()
    expect(page.locator("#limits")).to_contain_text("仅支持单参数")
    page.click("#exitBoard")
    print(
        "双轴上限/取消、6 组真实响应、无效组合隔离、整组应用/一次撤销与 PNG/脚本逐字节一致"
    )
    for source, recipe, title in [
        ("paper", "shade", "阴影票据"),
        ("card", "chart", "斜拍色卡"),
        ("fabrics", "stripe", "方向织纹"),
        ("shapes", "rings", "几何零件"),
        ("shapes", "parts", "几何零件"),
    ]:
        page.select_option("#samples", source)
        expect(page.locator("#name")).to_have_text(title + ".png")
        ready()
        expect(page.locator("#board")).to_have_text("对照 0")
        with page.expect_response("**/api/recipe"):
            page.select_option("#presets", recipe)
        expect(page.locator("#steps button")).to_have_count(
            3 if recipe in ["stripe", "shade", "chart"] else 4
        )
        ready()
        assert page.locator("#after").evaluate(
            "el=>el.decode().then(()=>el.naturalWidth>0)"
        )
    print("停止并重启扫描、旧响应隔离、更换样图清空快照、五份新增配方通过")
    assert not errors, errors
    assert all(url.startswith((URL, "data:", "blob:")) for url in seen)


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 880},
            permissions=["clipboard-read", "clipboard-write"],
        )
        verify(context.new_page(), Path(tmp))
        browser.close()
