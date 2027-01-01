"""Real browser malformed JSON imports preserve current recipe/preview and recover."""

import json
import os
import tempfile
from pathlib import Path

import cv2
from playwright.sync_api import expect, sync_playwright


def verify(page, folder):
    errors, render_requests = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request",
        lambda req: (
            render_requests.append(req.url) if "/api/render" in req.url else None
        ),
    )
    page.goto(os.environ["LAB_URL"] + "/?demo=calibrated_lens")
    expect(page.locator("#metricTitle")).to_have_text("标定校正 · 完整 K/D")
    expect(page.locator("#download")).to_be_enabled()

    def save(button, name):
        with page.expect_download() as event:
            page.locator(button).click()
        event.value.save_as(folder / name)
        return (folder / name).read_bytes()

    original = save("#source", "source.png")
    output = save("#download", "before.png")
    recipe_bytes = save("#save", "before.json")
    config = json.loads(recipe_bytes)
    code = page.locator("#script").text_content()
    after_src = page.locator("#after").get_attribute("src")
    source_src = page.locator("#before").get_attribute("src")
    # Browser JSON.stringify turns exponent overflow into null. Both this and
    # wrong root shape reach the 422 handler, while nested errors use core
    # recipe validation and syntax/size errors are handled before the request.
    invalid = json.loads(recipe_bytes)
    invalid["steps"][0]["enabled"] = False
    invalid["steps"][0]["params"]["calibration"]["camera_matrix"][2][2] = [1]
    unknown = {
        "version": 1,
        "steps": [{"op": "not-a-function", "enabled": False, "params": {}}],
    }
    samples = [
        ("syntax.json", b"{broken", "JSON 格式错误"),
        ("overflow.json", b"1e999", "请求 JSON 格式或对象类型无效"),
        ("array.json", b"[{}]", "请求 JSON 格式或对象类型无效"),
        ("disabled-nested.json", json.dumps(invalid).encode(), "第 1 步"),
        ("unknown.json", json.dumps(unknown).encode(), "未知算子"),
        ("oversized.json", b" " * 65537, "64 KiB"),
    ]
    start_count = len(render_requests)
    for name, raw, message in samples:
        page.locator("#json").set_input_files(
            {"name": name, "mimeType": "application/json", "buffer": raw}
        )
        expect(page.locator("#notice")).to_contain_text("载入失败")
        expect(page.locator("#notice")).to_contain_text(message)
        expect(page.locator("#download")).to_be_enabled()
        assert page.evaluate("steps") == config["steps"]
        assert page.locator("#after").get_attribute("src") == after_src
        assert page.locator("#before").get_attribute("src") == source_src
        assert page.locator("#script").text_content() == code
        expect(page.locator("#metricTitle")).to_have_text("标定校正 · 完整 K/D")
        assert len(render_requests) == start_count
    assert save("#download", "preserved.png") == output
    assert json.loads(save("#save", "preserved.json")) == config

    valid = {"version": 1, "steps": [{"op": "invert", "enabled": True, "params": {}}]}
    page.locator("#json").set_input_files(
        {
            "name": "recovery.json",
            "mimeType": "application/json",
            "buffer": json.dumps(valid).encode(),
        }
    )
    expect(page.locator("#title")).to_have_text("反色")
    expect(page.locator("#notice")).to_be_hidden()
    expect(page.locator("#download")).to_be_enabled()
    expect(page.locator("#metrics")).to_be_hidden()
    recovered = save("#download", "recovered.png")
    source = cv2.imread(str(folder / "source.png"), cv2.IMREAD_UNCHANGED)
    image = cv2.imread(str(folder / "recovered.png"), cv2.IMREAD_UNCHANGED)
    assert recovered != output and (image == cv2.bitwise_not(source)).all()
    assert save("#source", "source-after.png") == original
    assert json.loads(save("#save", "recovered.json")) == valid
    assert not errors, errors
    print(
        "Six malformed local imports preserved exact source, preview, recipe and code; valid recipe recovered without stale measurement",
        flush=True,
    )


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(
            executable_path=os.environ["CHROMIUM_PATH"], args=["--no-sandbox"]
        )
        verify(browser.new_page(), Path(tmp))
        browser.close()
