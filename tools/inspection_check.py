"""Verify the real inspector against OpenCV and numpy, with no analysis HTTP calls."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def check_report(result, a):
    h, w = a.shape[:2]
    assert (result["width"], result["height"]) == (w, h)
    gray = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(a)
    for name, chan in [("gray", gray), ("r", r), ("g", g), ("b", b)]:
        q = result["planes"][name]
        lo, hi = np.percentile(chan, [5, 95], method="inverted_cdf").astype(int)
        assert [q["p05"], q["p95"], q["p95_minus_p05"]] == [lo, hi, hi - lo]
        assert [q["minimum"], q["maximum"]] == [chan.min(), chan.max()]
        np.testing.assert_allclose(
            [q["mean"], q["std"], q["fraction_at_0"], q["fraction_at_255"]],
            [chan.mean(), chan.std(), (chan == 0).mean(), (chan == 255).mean()],
            atol=1e-9,
            rtol=1e-12,
        )
    n = max(0, h - 2) * max(0, w - 2)
    assert result["laplacian_interior_pixels"] == n
    if n:
        ref = cv2.Laplacian(gray, cv2.CV_64F, ksize=1)[1:-1, 1:-1].var()
        np.testing.assert_allclose(result["gray_laplacian_variance"], ref, atol=1e-9)
    else:
        assert result["gray_laplacian_variance"] is None


def verify(page, folder):
    faults, requests = [], []
    page.on("pageerror", lambda e: faults.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    expect(page.locator("#compare")).to_be_enabled()
    a = np.zeros((64, 96, 3), np.uint8)
    a[:, 48:] = 255
    a[7:22, 10:37] = [120, 209, 251]
    a[38:50, 56:80] = [30, 81, 221]
    encoded = cv2.imencode(".png", a)[1].tobytes()
    page.locator("#file").set_input_files(
        dict(name="private-fixture.png", mimeType="image/png", buffer=encoded)
    )
    page.locator("#search").fill("gaussian")
    page.locator('[data-library-focus="choose:gaussian"]').click()
    expect(page.locator("#field-k")).to_have_value("9")
    page.locator("#search").fill("invert")
    page.locator('[data-library-focus="append:invert"]').click()
    blur = cv2.GaussianBlur(a, (9, 9), 2)

    def inspect(expected, label):
        expect(page.locator("#compare")).to_be_enabled()
        count = len(requests)
        page.locator("#compare").click()
        expect(page.locator("#inspector")).to_be_visible()
        expect(page.locator("#charts section")).to_have_count(2)
        expect(page.locator("#charts section").first).to_contain_text("P5–P95")
        for plane in ["0", "1", "2", "gray"]:
            page.locator("#plane").select_option(plane)
        with page.expect_download() as event:
            page.locator("#saveInspect").click()
        event.value.save_as(folder / "stats.json")
        txt = (folder / "stats.json").read_text()
        assert "private-fixture" not in txt
        report = json.loads(txt)
        assert report["result_view"] == label
        check_report(report["original"], a)
        check_report(report["result"], expected)
        assert not [u for u in requests[count:] if "/api/" in u]
        page.locator("#exitInspect").click()
        return report

    inspect(255 - blur, "最终结果")
    page.locator("#steps button").first.click()
    page.locator("#intermediate").click()
    m = inspect(blur, "第 1 步输出")
    assert (
        m["result"]["gray_laplacian_variance"]
        < m["original"]["gray_laplacian_variance"]
    )
    page.locator("#field-k").fill("7")
    inspect(cv2.GaussianBlur(a, (7, 7), 2), "第 1 步输出")
    assert not faults, faults
    print(
        "Chromium inspector: original/final/current stage, all four channels verified "
        "against OpenCV/NumPy, new values after edit, local JSON, no extra API calls."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page()
        page.set_default_timeout(15000)
        verify(page, Path(tmp))
        browser.close()
