"""Replay overlapping file selection and an asset-changing example with real responses."""

import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(browser, folder, kind, newest):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=pair_diff")
    expect(page.locator("#title")).to_contain_text("双图绝对差")
    expect(page.locator("#download")).to_be_enabled()
    images = page.evaluate("([original.url, templateAsset.image.url])")
    width, height = page.evaluate("[original.width, original.height]")
    original_recipe = page.evaluate("recipe()")
    # Track completion of both real asynchronous handlers, not a fixed sleep.
    page.evaluate("""() => {
        window.settled = {preset: false, upload: false};
        window.responseReady = {};
        const originalLoad = loadRecipe;
        loadRecipe = (...args) => originalLoad(...args).finally(() => {settled.preset = true});
        const originalUpload = upload;
        upload = (...args) => originalUpload(...args).finally(() => {settled.upload = true});
        const ref = document.querySelector("#templateFile");
        const originalRef = ref.onchange;
        ref.onchange = (...args) => originalRef(...args).finally(() => {settled.upload = true});
    }""")
    upload_path = "upload" if kind == "source" else "template"
    # For the reference case, pause the last recall after recipe validation;
    # for the source case, pause the validation response itself.
    preset_path = "recipe" if kind == "source" else "recall"
    held = {}

    def intercept(route):
        key = route.request.url.rsplit("/", 1)[-1]
        if key == "recall" and route.request.post_data_json.get("kind") != "template":
            route.continue_()
            return
        held[key] = (route, route.fetch())
        page.evaluate("key => {responseReady[key] = true}", key)

    for path in (preset_path, upload_path):
        page.route("**/api/" + path, intercept)
    ix = 0 if kind == "source" else 1
    filename = kind + "-chosen.png"
    raw = np.zeros((height, width, 3), np.uint8)
    raw[:, : width // 3] = [23, 77, 191]
    raw[::5] = [91, 73, 119]
    file = dict(
        name=filename,
        mimeType="image/png",
        buffer=cv2.imencode(".png", raw)[1].tobytes(),
    )

    def preset():
        with page.expect_request(
            lambda req: (
                req.url.endswith("/api/" + preset_path)
                and (
                    preset_path != "recall"
                    or req.post_data_json.get("kind") == "template"
                )
            )
        ):
            page.locator("#presets").select_option("atlas-before")

    def choose_file():
        with page.expect_request("**/api/" + upload_path):
            page.locator("#file" if ix == 0 else "#templateFile").set_input_files(file)

    def complete(key, name):
        page.wait_for_function("key => responseReady[key]", arg=key)
        route, response = held[key]
        route.fulfill(response=response)
        page.wait_for_function("name => settled[name]", arg=name)

    if newest == "file":
        preset()
        choose_file()
        complete(preset_path, "preset")
        complete(upload_path, "upload")
        expect(page.locator("#name" if ix == 0 else "#templateName")).to_contain_text(
            filename, timeout=2000
        )
        assert page.evaluate("recipe()") == original_recipe
        assert (
            page.evaluate("([original.url,templateAsset.image.url])")[1 - ix]
            == images[1 - ix]
        )
        with page.expect_download() as ev:
            page.locator("#source" if ix == 0 else "#saveTemplate").click()
        path = folder / filename
        ev.value.save_as(path)
        np.testing.assert_array_equal(cv2.imread(str(path)), raw)
    else:
        choose_file()
        preset()
        complete(upload_path, "upload")
        complete(preset_path, "preset")
        expect(page.locator("#name")).to_contain_text("斜拍")
        expect(page.locator("#templateName")).to_contain_text("航图原版.png")
        assert page.evaluate("token") == "oblique"
        assert page.evaluate("templateAsset.token") == "atlas"
    expect(page.locator("#download")).to_be_enabled()
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        for kind in ("source", "reference"):
            for newest in ("file", "preset"):
                verify(browser, Path(tmp), kind, newest)
        browser.close()
    print(
        "Chromium: delayed real preset/source/reference responses in both intent orders; latest selection wins, no partial recipe or image swap, downloaded chosen pixels match."
    )
