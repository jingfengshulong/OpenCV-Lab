"""Real browser edit → independently computed pixels → standalone PNG and report."""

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
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    url = os.environ.get("LAB_URL", "http://127.0.0.1:8765")
    page.goto(url + "/?demo=custom_filter")
    expect(page.locator("#metricTitle")).to_have_text("3×3 相关 · 零位居中")
    expect(page.locator("#name")).to_contain_text("方向织纹")
    expect(page.locator(".kernel-grid input")).to_have_count(9)
    a = np.random.default_rng(927).integers(256, size=(263, 67, 3), dtype=np.uint8)
    page.locator("#file").set_input_files(
        {
            "name": "纹理.png",
            "mimeType": "image/png",
            "buffer": cv2.imencode(".png", a)[1].tobytes(),
        }
    )
    expect(page.locator("#inMeta")).to_contain_text("67 × 263")
    page.locator("#field-border").select_option("复制边缘")
    page.locator("#field-w22").fill("0.75")
    panel = page.locator("details").filter(
        has=page.get_by_text("快速填入 3×3 预设", exact=True)
    )
    panel.locator("summary").press("Enter")

    assert panel.locator(".kernel-presets").evaluate(
        "el => el.scrollWidth <= el.clientWidth"
    )

    def preset(name):
        panel.get_by_role("button", name=name, exact=True).press("Enter")

    for name in ["恒等", "锐化", "拉普拉斯", "Sobel X", "均值", "高斯近似", "浮雕"]:
        preset(name)
    expect(page.locator("#slider-delta")).to_have_value("128")
    expect(page.locator("#field-display")).to_have_value("直接截断")
    # Returning with one undo must restore all parameters, including both slider mirrors.
    page.locator("#undo").click()
    expect(page.locator("#field-w22")).to_have_value("4")
    expect(page.locator("#field-divisor")).to_have_value("16")
    expect(page.locator("#slider-divisor")).to_have_value("16")
    expect(page.locator("#field-delta")).to_have_value("0")
    expect(page.locator("#slider-delta")).to_have_value("0")
    expect(page.locator("#field-border")).to_have_value("复制边缘")
    expect(page.locator("#metricNote")).to_contain_text("[0.125, 0.25, 0.125]")
    page.locator("#redo").click()
    expect(page.locator("#field-w22")).to_have_value("0")
    expect(page.locator("#field-delta")).to_have_value("128")
    # Recover even from invalid pending input; apply a new preset, then edit its middle row.
    page.locator("#field-w11").fill("0.125")
    expect(page.locator("#download")).to_be_disabled()
    panel.locator("summary").press("Enter")
    preset("Sobel Y")
    expect(page.locator("#metricTitle")).to_have_text("3×3 相关 · 零位居中")
    expect(page.locator("#metricNote")).to_contain_text("[-1, -2, -1]")
    expect(page.locator("#field-border")).to_have_value("复制边缘")
    page.locator("#field-w21").fill("-1.25")
    page.locator("#field-w23").fill("1.25")
    page.locator("#field-w22").fill("0.125")
    expect(page.locator("#download")).to_be_disabled()
    expect(page.locator("#notice")).to_contain_text("第 2 行第 2 列 允许范围")
    page.locator("#field-w22").fill("0.5")
    page.locator("#field-divisor").fill("2")
    page.locator("#field-delta").fill("-13")
    page.locator("#field-display").select_option("取绝对值")
    expect(page.locator("#metricTitle")).to_have_text("3×3 相关 · 取绝对值")
    expect(page.locator("#metricNote")).to_contain_text("[-0.625, 0.25, 0.625]")
    expect(page.locator("#metricGrid")).to_contain_text("BORDER_REPLICATE")

    def get(button, filename):
        with page.expect_download() as event:
            page.locator("#" + button).click()
        event.value.save_as(folder / filename)

    get("save", "recipe.json")
    baked = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))["steps"][
        0
    ]["params"]
    weights = [[-1, -2, -1], [-1.25, 0.5, 1.25], [1, 2, 1]]
    expected_params = {
        f"w{r}{c}": v for r, row in enumerate(weights, 1) for c, v in enumerate(row, 1)
    }
    assert baked == dict(
        expected_params, divisor=2, delta=-13, border="复制边缘", display="取绝对值"
    )
    get("source", "source.png")
    get("download", "web.png")
    get("saveReport", "web.json")
    page.locator("#python").click()
    get("savePy", "recipe.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "recipe.py",
            "source.png",
            "cli.png",
            "--report",
            "cli.json",
        ],
        cwd=folder,
        check=True,
        timeout=60,
    )
    report = json.loads((folder / "web.json").read_text(encoding="utf-8"))
    expected_kernel = (np.array(weights) / 2).tolist()
    assert report["1"]["kernel"] == expected_kernel
    h, w = a.shape[:2]
    pad = np.pad(a.astype(float), ((1, 1), (1, 1), (0, 0)), mode="edge")
    raw = (
        sum(
            k * pad[y : y + h, x : x + w]
            for y, row in enumerate(expected_kernel)
            for x, k in enumerate(row)
        )
        - 13
    )
    expected = np.rint(abs(raw)).clip(0, 255).astype(np.uint8)
    assert report["1"]["raw_range"] == [raw.min(), raw.max()]
    assert np.array_equal(expected, cv2.imread(str(folder / "web.png")))
    assert (folder / "cli.png").read_bytes() == (folder / "web.png").read_bytes()
    assert json.loads((folder / "cli.json").read_text(encoding="utf-8")) == report
    assert not errors, errors
    print(
        "真实浏览器：八种预设键盘操作、原子撤销重做、预设后微调、非法步长恢复、边界、符号响应、逐像素独立真值及离线 PNG/JSON 复现通过"
    )


def verify5(page, folder):
    """Keyboard presets, actual edits, independent wide asymmetric response, offline replay."""
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    url = os.environ.get("LAB_URL", "http://127.0.0.1:8765")
    page.goto(url + "/?demo=custom_filter5")
    expect(page.locator("#metricTitle")).to_have_text("5×5 相关 · 直接截断")
    grid = page.locator(".kernel-grid")
    expect(grid.locator("input")).to_have_count(25)
    coordinates = grid.locator("input").evaluate_all(
        "els => els.map(el => [el.offsetLeft, el.offsetTop])"
    )
    assert len({c[0] for c in coordinates}) == len({c[1] for c in coordinates}) == 5, (
        coordinates
    )
    a = np.random.default_rng(705).integers(256, size=(259, 32, 3), dtype=np.uint8)
    page.locator("#file").set_input_files(
        {
            "name": "宽核.png",
            "mimeType": "image/png",
            "buffer": cv2.imencode(".png", a)[1].tobytes(),
        }
    )
    expect(page.locator("#inMeta")).to_contain_text("32 × 259")
    panel = page.locator("details").filter(
        has=page.get_by_text("快速填入 5×5 预设", exact=True)
    )
    panel.locator("summary").press("Enter")
    for name, divisor, center in [
        ("恒等", "1", "1"),
        ("均值", "25", "1"),
        ("二项式平滑", "256", "36"),
        ("水平差分（跨四格）", "1", "0"),
    ]:
        panel.get_by_role("button", name=name, exact=True).press("Enter")
        expect(page.locator("#field-divisor")).to_have_value(divisor)
        expect(page.locator("#field-w33")).to_have_value(center)
    page.locator("#field-w15").fill("64.25")
    expect(page.locator("#download")).to_be_disabled()
    page.locator("#field-w15").fill("0.5")
    page.locator("#field-w51").fill("-0.25")
    page.locator("#field-divisor").fill("2")
    page.locator("#field-border").select_option("常量零")
    expect(page.locator("#metricTitle")).to_have_text("5×5 相关 · 零位居中")
    expect(page.locator("#metricGrid")).to_contain_text("BORDER_CONSTANT")
    expect(page.locator("#metricNote")).to_contain_text("[-0.125, 0, 0, 0, 0]")

    def get(button, filename):
        with page.expect_download() as event:
            page.locator("#" + button).click()
        event.value.save_as(folder / filename)

    get("save", "5-recipe.json")
    get("source", "5-source.png")
    get("download", "5-web.png")
    get("saveReport", "5-web.json")
    page.locator("#python").click()
    get("savePy", "5.py")
    weights = np.zeros((5, 5))
    weights[0, 4], weights[2, 0], weights[2, 4], weights[4, 0] = 0.5, -1, 1, -0.25
    step = json.loads((folder / "5-recipe.json").read_text(encoding="utf-8"))["steps"][
        0
    ]
    assert step["op"] == "custom_filter5"
    assert step["params"] == {
        **{f"w{r + 1}{c + 1}": v for (r, c), v in np.ndenumerate(weights)},
        "divisor": 2,
        "display": "零位居中",
        "delta": 0,
        "border": "常量零",
    }
    h, w = a.shape[:2]
    padded = np.pad(a.astype(float), [(2, 2), (2, 2), (0, 0)])
    raw = sum(
        v / 2 * padded[r : r + h, c : c + w] for (r, c), v in np.ndenumerate(weights)
    )
    expected = np.rint(raw + 128).clip(0, 255).astype(np.uint8)
    np.testing.assert_array_equal(cv2.imread(str(folder / "5-web.png")), expected)
    report = json.loads((folder / "5-web.json").read_text(encoding="utf-8"))
    assert report["1"]["raw_range"] == [raw.min(), raw.max()]
    assert report["1"]["kernel"] == (weights / 2).tolist()
    subprocess.run(
        [
            sys.executable,
            "-I",
            "5.py",
            "5-source.png",
            "5-cli.png",
            "--report",
            "5-cli.json",
        ],
        cwd=folder,
        check=True,
        timeout=60,
    )
    assert (folder / "5-cli.png").read_bytes() == (folder / "5-web.png").read_bytes()
    assert json.loads((folder / "5-cli.json").read_text(encoding="utf-8")) == report
    assert not errors, errors
    print("5×5：四个预设、25 格参数、手算像素和浮点范围、离线 PNG 及 JSON 一致")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(20000)
        verify(page, Path(temp))
        verify5(page, Path(temp))
        browser.close()
