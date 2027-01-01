"""Live controls, measured output, recipe and standalone subpixel-corner reproducibility."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=corners")
    expect(page.locator("#title")).to_have_text("Shi-Tomasi 角点")
    y, x = np.indices((72, 90))
    a = np.rint(
        127.5 + 120 * np.tanh((x - 35.28) / 1.3) * np.tanh((y - 31.69) / 1.3)
    ).astype(np.uint8)
    (folder / "input.png").write_bytes(cv2.imencode(".png", a)[1].tobytes())
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")
    expect(page.locator("#steps small").first).to_contain_text("90×72")

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        path = folder / name
        event.value.save_as(path)
        return path

    expect(page.locator("#metricGrid")).to_contain_text("1 / 0")
    expect(page.locator("#field-radius")).to_be_disabled()
    page.locator("#field-refine").select_option("亚像素")
    expect(page.locator("#metricGrid")).to_contain_text("1 / 1")
    for key, value in [("radius", "6"), ("iterations", "40"), ("epsilon", "0.005")]:
        page.locator("#field-" + key).fill(value)
    page.locator("#field-refine").select_option("整像素")
    expect(page.locator("#metricGrid")).to_contain_text("1 / 0")
    expect(page.locator("#field-iterations")).to_be_disabled()
    page.locator("#field-refine").select_option("亚像素")
    expect(page.locator("#metricGrid")).to_contain_text("1 / 1")
    save("#download", "preview.png")
    recipe = json.loads(save("#save", "recipe.json").read_text())["steps"][0]
    assert recipe["op"] == "corners"
    params = dict(
        count=120,
        quality=0.03,
        distance=12,
        refine="亚像素",
        radius=6,
        iterations=40,
        epsilon=0.005,
    )
    assert recipe["params"] == params
    live = json.loads(save("#saveReport", "live.json").read_text())
    assert live["1"]["params"] == params
    p = live["1"]["corners"][0]
    assert (
        p["subpixel_used"]
        and np.linalg.norm(np.array(p["final_xy"]) - [35.28, 31.69]) < 0.08
    )
    page.locator("#python").click()
    save("#savePy", "offline.py")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "offline.py",
            "input.png",
            "offline.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "offline.png").read_bytes() == (
        folder / "preview.png"
    ).read_bytes()
    assert json.loads((folder / "offline.json").read_text()) == live
    assert not errors, errors
    print(
        "Chromium: corner refinement on/off/on and window/iteration/epsilon controls; PNG and report reproduced exactly by downloaded CLI."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(16000)
        verify(page, Path(temp))
        browser.close()
