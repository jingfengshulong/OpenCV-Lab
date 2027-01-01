"""Exercise the workbench's real download and transactional restore in Chromium."""

import base64
import io
import json
import os
import shutil
import zipfile

import cv2
import numpy as np
from packet_check import file
from playwright.sync_api import expect, sync_playwright


def verify(page):
    errors, held = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765"))
    button = page.locator("#packet")
    expect(button).to_be_enabled()
    a = np.arange(58 * 73, dtype=np.uint8).reshape(58, 73)
    ref = 255 - a
    source_file = file("start.png", cv2.imencode(".png", a)[1].tobytes())
    ref_file = file("ref.png", cv2.imencode(".png", ref)[1].tobytes())
    page.locator("#file").set_input_files(source_file)
    expect(page.locator("#name")).to_have_text("start.png")
    ops = page.request.get(
        os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/api/init"
    ).json()["ops"]

    def step(key):
        op = next(o for o in ops if o["id"] == key)
        return {
            "op": key,
            "enabled": True,
            "params": {p["key"]: p["default"] for p in op["params"]},
        }

    recipe = {
        "version": 1,
        "steps": [step("pair_blend"), step("paint_mask"), step("invert")],
    }
    recipe["steps"][0]["params"]["weight"] = 0.3
    page.locator("#json").set_input_files(
        file("one.json", json.dumps(recipe).encode(), "application/json")
    )
    expect(page.locator("#pickTemplate")).to_be_visible()
    page.locator("#templateFile").set_input_files(ref_file)
    expect(page.locator("#templateName")).to_contain_text("ref.png")
    expect(button).to_be_enabled()
    with page.expect_download() as event:
        button.click()
    binary = event.value.path().read_bytes()
    with zipfile.ZipFile(io.BytesIO(binary)) as z:
        expected = {
            name: z.read(name)
            for name in ["result.png", "input.png", "template.png", "mask.png"]
        }

    def pixels(id_):
        return base64.b64decode(
            page.locator("#" + id_).get_attribute("src").split(",")[1]
        )

    def state():
        return page.evaluate("() => sessionStorage.getItem('cv-lab-edit-11')")

    def restore(data):
        page.locator("#packetFile").set_input_files(
            file("packet.zip", data, "application/zip")
        )

    page.locator("#file").set_input_files(ref_file)
    expect(page.locator("#name")).to_have_text("ref.png")
    page.locator("#json").set_input_files(
        file(
            "two.json",
            json.dumps({"version": 1, "steps": [step("invert")]}).encode(),
            "application/json",
        )
    )
    expect(page.locator("#steps small")).to_have_count(1)
    expect(button).to_be_enabled()
    before_bad = state(), pixels("after")
    restore(b"not a ZIP")
    expect(page.locator("#notice")).to_contain_text("当前编辑未改动")
    assert (state(), pixels("after")) == before_bad
    restore(binary)
    expect(page.locator("#name")).to_have_text("input.png")
    expect(button).to_be_enabled()
    assert json.loads(state())["recipe"] == recipe
    assert (
        pixels("before") == expected["input.png"]
        and pixels("thumb") == expected["template.png"]
    )
    assert pixels("after") == expected["result.png"]
    expect(page.locator("#undo")).to_be_disabled()
    with page.expect_download() as after_event:
        button.click()
    with zipfile.ZipFile(after_event.value.path()) as z:
        assert z.read("mask.png") == expected["mask.png"]

    # Make this editor's current source/reference the oldest entries in full caches.
    # Other clients may fill the caches without changing this tab's displayed state.
    for path, count in [("upload", 3), ("template", 7)]:
        for _ in range(count):
            assert page.request.post(
                f"{page.url.rstrip('/')}/api/{path}",
                headers={"X-Lab": "1", "Content-Type": "application/octet-stream"},
                data=source_file["buffer"],
            ).ok

    page.route("**/api/experiment/restore", lambda r: held.append(r))
    with page.expect_request(lambda r: r.url.endswith("/experiment/restore")):
        restore(binary)
    revised = {"version": 1, "steps": recipe["steps"][:-1]}
    page.locator("#remove").click()
    expect(page.locator("#steps small")).to_have_count(2)
    expect(button).to_be_enabled()
    new = state()
    assert json.loads(new)["recipe"] == revised

    def finish_stale():
        route = held.pop()
        reply = route.fetch()
        assert reply.ok
        with page.expect_response(lambda r: r.url.endswith("/experiment/restore")):
            route.fulfill(response=reply)
        page.wait_for_timeout(350)

    finish_stale()
    assert state() == new and not errors, errors
    # The browser may still display previously rendered pixels. Export again to prove
    # both active tokens really survived on the server and the edited recipe is in use.
    with page.expect_download() as latest:
        button.click()
    with zipfile.ZipFile(latest.value.path()) as z:
        assert z.read("input.png") == expected["input.png"]
        assert z.read("template.png") == expected["template.png"]
        assert json.loads(z.read("recipe.json")) == revised

    # Source replacement, rather than an edit to the recipe, must win as well.
    with page.expect_request(lambda r: r.url.endswith("/experiment/restore")):
        restore(binary)
    page.locator("#file").set_input_files(source_file)
    expect(page.locator("#name")).to_have_text("start.png")
    expect(button).to_be_enabled()
    new = state()
    finish_stale()
    assert state() == new and not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1200, "height": 850})
        page.set_default_timeout(12000)
        verify(page)
        browser.close()
        print("双图与掩码下载→还原逐字节一致；损坏包及过期还原不改变编辑状态")
