"""Verify native original/current/final scanlines and export in a real browser."""

import csv
import math
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def run(page, folder):
    req, errors = [], []
    page.on("request", lambda r: req.append(r.url))
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    expect(page.locator("#compare")).to_be_enabled()
    y, x = np.indices((51, 73))
    a = np.uint8(
        np.stack(
            [(x + 3 * y) % 256, (150 + 2 * x - y) % 256, (70 + 4 * y - x) % 256], axis=2
        )
    )
    page.locator("#file").set_input_files(
        dict(
            name="private.png",
            mimeType="image/png",
            buffer=cv2.imencode(".png", a)[1].tobytes(),
        )
    )
    page.locator("#search").fill("resize")
    page.locator('[data-library-focus="choose:resize"]').click()
    page.locator("#field-percent").fill("50")
    page.locator("#search").fill("invert")
    page.locator('[data-library-focus="append:invert"]').click()

    def inspect(expected, label):
        expect(page.locator("#compare")).to_be_enabled()
        expect(page.locator("#resultTitle")).to_have_text(label)
        n = len(req)
        page.locator("#compare").click()
        page.locator("#profileDetails summary").click()
        for direction, plane, key, fixed in [
            ("row", "gray", "gray", 23),
            ("column", "0", "r", 45),
        ]:
            page.locator("#profileAxis").select_option(direction)
            page.locator("#plane").select_option(plane)
            page.locator("#profilePos").fill(str(fixed))
            expect(page.locator("#profileMarker")).to_be_visible()
            expect(page.locator("#profileInfo")).to_contain_text(str(fixed))
            with page.expect_download() as dl:
                page.locator("#saveProfile").click()
            dl.value.save_as(folder / "line.csv")
            with (folder / "line.csv").open(newline="") as f:
                records = list(csv.DictReader(f))
            size = a.shape[0 if direction == "row" else 1]
            j = 0
            for name, img in [("original", a), ("result", expected)]:
                h, w = img.shape[:2]
                pixels = (
                    cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    if key == "gray"
                    else img[:, :, 2]
                )
                coord = math.floor(
                    fixed * ((h if direction == "row" else w) - 1) / (size - 1) + 0.5
                )
                for i in range(w if direction == "row" else h):
                    xx, yy = (i, coord) if direction == "row" else (coord, i)
                    assert records[j] == dict(
                        image=name,
                        axis=direction,
                        channel=key,
                        x=str(xx),
                        y=str(yy),
                        value=str(pixels[yy, xx]),
                    )
                    j += 1
            assert j == len(records)
        assert not any("/api/" in url for url in req[n:])
        page.locator("#exitInspect").click()

    half = cv2.resize(a, (36, 26), interpolation=cv2.INTER_AREA)
    inspect(255 - half, "最终结果")
    page.locator("#steps button").first.click()
    page.locator("#intermediate").click()
    inspect(half, "第 1 步输出")
    page.locator("#field-percent").fill("80")
    inspect(cv2.resize(a, (58, 41), interpolation=cv2.INTER_AREA), "第 1 步输出")
    assert not errors, errors
    print(
        "Chromium line profile: original/changed intermediate/final and unequal sizes, "
        "native row and column CSV verified for every coordinate/value, no extra API."
    )


if __name__ == "__main__":
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        b = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        p = b.new_page()
        p.set_default_timeout(15000)
        run(p, Path(tmp))
        b.close()
