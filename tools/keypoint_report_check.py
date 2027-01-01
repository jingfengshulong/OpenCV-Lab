"""Check live ORB parameter changes, native pixels and a downloaded standalone replay."""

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
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=orb")
    expect(page.locator("#title")).to_have_text("ORB 关键点")
    a = np.random.default_rng(11).integers(0, 256, (236, 302), np.uint8)
    cv2.imwrite(str(folder / "input.png"), a)
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#name")).to_have_text("input.png")

    def save(selector, name):
        with page.expect_download() as dl:
            page.locator(selector).click()
        path = folder / name
        dl.value.save_as(path)
        return path

    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    for count in (60, 360):
        page.locator("#field-count").fill(str(count))
        native = cv2.ORB_create(nfeatures=count, nlevels=6, fastThreshold=18).detect(
            a, None
        )
        expect(page.locator("#metricGrid")).to_contain_text(
            f"{min(len(native), 100)} / {len(native)}"
        )
        live = json.loads(save("#saveReport", "live.json").read_text())
        assert live["1"]["count"] == live["1"]["detected_count"] == len(native)
        assert live["1"]["params"]["count"] == count
        assert live["1"]["points"] == [
            [*p.pt, p.size, p.angle, p.response, p.octave]
            for p in sorted(native, key=lambda p: -p.response)[:100]
        ]
    pixels = cv2.drawKeypoints(
        cv2.cvtColor(a, cv2.COLOR_GRAY2BGR),
        native,
        None,
        (255, 94, 30),
        cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    preview = save("#download", "preview.png")
    np.testing.assert_array_equal(cv2.imread(str(preview)), pixels)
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
        timeout=40,
    )
    assert (folder / "offline.png").read_bytes() == preview.read_bytes()
    assert json.loads((folder / "offline.json").read_text()) == live
    assert not errors, errors
    print(
        "Chromium: ORB controls 60/360; native points and scale glyphs, downloaded script PNG/JSON exact."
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
