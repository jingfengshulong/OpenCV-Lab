"""真实浏览器：示例配方换图、独立 Python 精确复跑，以及同名用户配方不换图。"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def verify(page, folder):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    expect(page.locator("#steps button").first).to_be_visible()

    def download(id, path):
        with page.expect_download() as event:
            page.locator("#" + id).click()
        event.value.save_as(path)

    for name, source, ref, title, field, low, high in [
        ("impulse-median-score", "航图原版", "航图原版", "全图差异", "psnr_db", 27, 28),
        (
            "motion-restore-score",
            "水平五点运动模糊标板",
            "未模糊的几何标板",
            "全图差异",
            "psnr_db",
            39,
            41,
        ),
        ("atlas-ssim", "斜拍航图", "航图原版", "SSIM", "mean_ssim", 0.85, 1),
        (
            "flange-mask-score",
            "多孔支架",
            "支架几何标注",
            "预测对标注",
            "iou",
            0.9,
            0.99,
        ),
    ]:
        dest = folder / name
        dest.mkdir()
        page.select_option("#presets", name)
        expect(page.locator("#metricTitle")).to_contain_text(title)
        expect(page.locator("#name")).to_contain_text(source)
        expect(page.locator("#templateName")).to_contain_text(ref)
        expect(page.locator("#notice")).to_be_hidden()
        for button, path in [
            ("source", "input.png"),
            ("saveTemplate", "ref.png"),
            ("save", "recipe.json"),
            ("download", "web.png"),
            ("saveReport", "web.json"),
        ]:
            download(button, dest / path)
        page.locator("#python").click()
        download("savePy", dest / "lab.py")
        page.locator("#close").click()
        subprocess.run(
            [
                sys.executable,
                "-I",
                "lab.py",
                "input.png",
                "offline.png",
                "--template",
                "ref.png",
                "--report",
                "offline.json",
            ],
            cwd=dest,
            check=True,
            timeout=60,
        )
        assert (dest / "web.png").read_bytes() == (dest / "offline.png").read_bytes()
        report = json.loads((dest / "web.json").read_text(encoding="utf-8"))
        assert report == json.loads((dest / "offline.json").read_text(encoding="utf-8"))
        recipe = json.loads((dest / "recipe.json").read_text(encoding="utf-8"))
        assert low < report[str(len(recipe["steps"]))][field] < high

    # A user can reuse JSON on other data. A matching built-in filename is not a
    # request to replace that user's input or silently borrow an old reference.
    page.locator("#file").set_input_files(folder / "atlas-ssim" / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    page.locator("#json").set_input_files(
        dict(
            name="flange-mask-score.json",
            mimeType="application/json",
            buffer=(dest / "recipe.json").read_bytes(),
        )
    )
    expect(page.locator("#notice")).to_contain_text("参考图")
    expect(page.locator("#download")).to_be_disabled()
    expect(page.locator("#name")).to_have_text("input.png")
    assert not errors, errors
    print(
        "Four research recipes: correct built-in pair, exact offline PNG/JSON replay; same-name JSON preserves uploaded input and requests a reference."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(20000)
        verify(page, Path(temp))
        browser.close()
