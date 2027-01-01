"""Actual Chromium touch-emulated workflows; not a physical-device certification."""

import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify(browser, viewport, root):
    context = browser.new_context(
        viewport=viewport, is_mobile=True, has_touch=True, device_scale_factor=2
    )
    page = context.new_page()
    page.set_default_timeout(15000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(os.environ["LAB_URL"])
    expect(page.locator("#download")).to_be_enabled()
    assert page.evaluate(
        "navigator.maxTouchPoints > 0 && matchMedia('(pointer: coarse)').matches"
    )

    def no_overflow(label, modal=None):
        dims = page.evaluate("[document.documentElement.scrollWidth, innerWidth]")
        assert dims[0] <= dims[1] + 1, (label, dims, viewport)
        if modal:
            d = page.locator(modal).evaluate(
                "e => [e.scrollWidth,e.clientWidth,e.getBoundingClientRect().toJSON()]"
            )
            assert d[0] <= d[1] + 1, (label, d)
            assert d[2]["left"] >= -1 and d[2]["right"] <= dims[1] + 1, (label, d)

    def save(selector, file):
        with page.expect_download() as event:
            page.locator(selector).tap()
        event.value.save_as(root / file)
        return root / file

    no_overflow("initial")
    source = cv2.imread(str(save("#source", "source.png")), cv2.IMREAD_COLOR)
    page.locator("#search").tap()
    page.locator("#search").fill("resize")
    page.locator('[data-library-focus="choose:resize"]').tap()
    expect(page.locator("#title")).to_have_text("缩放尺寸")
    expect(page.locator("#download")).to_be_enabled()
    slider = page.locator("#slider-percent")
    field = page.locator("#field-percent")
    before = field.input_value()
    slider.scroll_into_view_if_needed()
    box = slider.bounding_box()
    current = slider.evaluate(
        "e => (e.valueAsNumber-Number(e.min))/(Number(e.max)-Number(e.min))"
    )
    # Native touch events via Chromium CDP, not mouse emulation or synthetic JS click.
    client = context.new_cdp_session(page)
    x = box["x"] + 8 + current * (box["width"] - 16)
    y = box["y"] + box["height"] / 2
    end = box["x"] + 8 + 0.25 * (box["width"] - 16)
    if abs(end - x) < 15:
        end = box["x"] + 8 + 0.40 * (box["width"] - 16)

    def touch(kind, xx=None, yy=None):
        client.send(
            "Input.dispatchTouchEvent",
            {"type": kind, "touchPoints": [] if xx is None else [{"x": xx, "y": yy}]},
        )

    touch("touchStart", x, y)
    for i in range(1, 7):
        touch("touchMove", x + (end - x) * i / 6, y)
    touch("touchEnd")
    expect(field).not_to_have_value(before)
    chosen = int(field.input_value())
    expect(page.locator("#download")).to_be_enabled()
    result = cv2.imread(str(save("#download", "result.png")), cv2.IMREAD_COLOR)
    h, w = source.shape[:2]
    expected = cv2.resize(
        source,
        (round(w * chosen / 100), round(h * chosen / 100)),
        interpolation=cv2.INTER_AREA,
    )
    np.testing.assert_array_equal(result, expected)
    no_overflow("slider")

    page.locator("#compare").tap()
    expect(page.locator("#inspector")).to_be_visible()
    page.locator("#profileDetails summary").tap()
    page.locator("#profileAxis").select_option("region")
    expect(page.locator("#saveProfile")).to_be_disabled()
    expect(page.locator("#regionStats")).to_be_hidden()
    no_overflow("region mode", "#inspector")
    wipe = page.locator("#wipe")
    # Touch two native result-grid locations. Use positions well inside the
    # actual image, deriving pixel coordinates from the real layout box.
    points = []
    for fx, fy in ((0.25, 0.23), (0.65, 0.62)):
        wipe.scroll_into_view_if_needed()
        frame = wipe.bounding_box()
        x, y = frame["x"] + fx * frame["width"], frame["y"] + fy * frame["height"]
        assert 0 <= x < viewport["width"] and 0 <= y < viewport["height"], (
            "unreachable grid",
            frame,
            viewport,
        )
        page.touchscreen.tap(x, y)
        expected_point = [int(fx * result.shape[1]), int(fy * result.shape[0])]
        # Physical CSS coordinates can round to a neighboring native pixel;
        # use the actual measured coordinates while checking they are on target.
        fields = page.locator("#segmentControls input").evaluate_all(
            "es=>es.map(e=>e.value)"
        )
        selected = list(map(int, fields[2 * len(points) : 2 * len(points) + 2]))
        assert (
            max(abs(a - b) for a, b in zip(selected, expected_point, strict=True)) <= 2
        ), (selected, expected_point, frame)
        points.append(selected)
        if len(points) == 1:
            expect(page.locator("#saveProfile")).to_be_disabled()
    expect(page.locator("#regionStats")).to_be_visible()
    expect(page.locator("#saveProfile")).to_be_enabled()
    no_overflow("region selected", "#inspector")
    data = json.loads(save("#saveProfile", "region.json").read_text())
    x0, x1 = sorted([points[0][0], points[1][0]])
    y0, y1 = sorted([points[0][1], points[1][1]])
    assert data["rect"] == {
        "x": x0,
        "y": y0,
        "width": x1 - x0 + 1,
        "height": y1 - y0 + 1,
    }
    sub = result[y0 : y1 + 1, x0 : x1 + 1]
    assert data["pixel_count"] == sub.shape[0] * sub.shape[1]
    np.testing.assert_allclose(
        data["planes"]["r"]["mean"], sub[:, :, 2].mean(), atol=1e-9
    )
    page.locator("#exitInspect").tap()
    expect(page.locator("#inspector")).not_to_be_visible()
    page.locator("#compare").tap()
    page.locator("#profileDetails summary").tap()
    page.locator("#profileAxis").select_option("region")
    expect(page.locator("#saveProfile")).to_be_disabled()
    expect(page.locator("#regionStats")).to_be_hidden()
    page.locator("#exitInspect").tap()

    export = page.locator("#exportStep")
    export.tap()
    expect(page.locator("#stepPython")).to_be_visible()
    no_overflow("single-step export", "#stepExport")
    recipe = json.loads(save("#stepRecipe", "step.json").read_text())
    assert (
        recipe["steps"][0]["op"] == "resize"
        and recipe["steps"][0]["params"]["percent"] == chosen
    )
    np.testing.assert_array_equal(
        cv2.imread(str(save("#stepInputPng", "step-input.png"))), source
    )
    page.locator("#exitStepExport").tap()
    expect(page.locator("#stepExport")).not_to_be_visible()
    expect(export).to_be_focused()
    no_overflow("restored workbench")

    # Also exercise actual pointer-captured crop selection on a processed grid.
    page.locator("#search").fill("裁剪 ROI")
    page.locator('[data-library-focus="append:crop"]').tap()
    expect(page.locator("#title")).to_have_text("裁剪 ROI")
    expect(page.locator("#download")).to_be_enabled()
    page.locator("#editGeo").tap()
    expect(page.locator("#geometry")).to_be_visible()
    no_overflow("crop modal", "#geometry")
    canvas = page.locator("#geoCanvas")
    canvas.scroll_into_view_if_needed()
    frame = canvas.bounding_box()
    start = (frame["x"] + 0.16 * frame["width"], frame["y"] + 0.18 * frame["height"])
    finish = (frame["x"] + 0.73 * frame["width"], frame["y"] + 0.76 * frame["height"])
    page.evaluate("""() => {
      window.dragEvents=[];
      for (const type of ["pointerdown","pointerup","pointercancel","gotpointercapture","lostpointercapture"]) {
        document.addEventListener(type, e => window.dragEvents.push([type,e.target.id,e.pointerId,e.timeStamp]),true)
      }
    }""")
    touch("touchStart", *start)
    for i in range(1, 7):
        page.wait_for_timeout(55)  # evenly paced finger motion (330 ms total)
        touch(
            "touchMove",
            *(a + (b - a) * i / 6 for a, b in zip(start, finish, strict=True)),
        )
    touch("touchEnd")
    capture = page.evaluate("window.dragEvents")
    canvas_events = [e for e in capture if e[1] == "geoCanvas"]
    types = [e[0] for e in canvas_events]
    assert types == [
        "pointerdown",
        "gotpointercapture",
        "pointerup",
        "lostpointercapture",
    ], capture
    assert len({e[2] for e in canvas_events}) == 1
    assert page.evaluate("editor.drag === null")

    limits = page.locator("#geoNumbers input").evaluate_all(
        "es=>es.map(e=>e.valueAsNumber)"
    )
    target = [
        round(0.16 * result.shape[1]),
        round(0.18 * result.shape[0]),
        round(0.73 * result.shape[1]),
        round(0.76 * result.shape[0]),
    ]
    assert max(abs(a - b) for a, b in zip(limits, target, strict=True)) <= 2, (
        limits,
        target,
        frame,
    )
    left, top, right, bottom = map(int, limits)
    button = page.locator("#geoApply")
    button.scroll_into_view_if_needed()
    button_box = button.bounding_box()
    bx = button_box["x"] + button_box["width"] / 2
    by = button_box["y"] + button_box["height"] / 2
    # Same CDP touch session; no post-gesture sleep or retry.
    touch("touchStart", bx, by)
    touch("touchEnd")
    expect(page.locator("#geometry")).not_to_be_visible()
    expect(page.locator("#download")).to_be_enabled()
    crop = cv2.imread(str(save("#download", "crop.png")), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(crop, result[top:bottom, left:right])
    no_overflow("crop applied")
    assert not errors, errors
    print(
        f"Touch {viewport['width']}x{viewport['height']}: slider {before}->{chosen}, ROI {data['rect']}, step export and focus, touch crop {limits}, PNG exact",
        flush=True,
    )
    context.close()


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as raw:
        b = pw.chromium.launch(
            executable_path=os.environ["CHROMIUM_PATH"], args=["--no-sandbox"]
        )
        for viewport in ({"width": 390, "height": 844}, {"width": 820, "height": 1180}):
            root = Path(raw) / str(viewport["width"])
            root.mkdir()
            verify(b, viewport, root)
        b.close()
