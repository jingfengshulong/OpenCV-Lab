"""Shared real-download assertions for circle and line browser checks."""

import csv
import json

from playwright.sync_api import expect


def assert_geometry_csv(page, folder, op, expected_count=None, step=1):
    # The two export formats must describe the same accepted report, without
    # re-rendering or requesting any more geometry from the server.
    expect(page.locator("#saveGeometryCsv")).to_be_visible()
    expect(page.locator("#saveGeometryCsv")).to_be_enabled()
    requests = []

    def observe(request):
        if request.url.endswith("/api/render"):
            requests.append(request.url)

    page.on("request", observe)
    try:
        files = {}
        for button, name in (
            ("#saveGeometryCsv", f"step-{step}-{op}.csv"),
            ("#saveReport", "features.json"),
        ):
            with page.expect_download() as event:
                page.locator(button).click()
            assert event.value.suggested_filename == name
            path = folder / name
            event.value.save_as(path)
            files[button] = path
        assert not requests, requests
    finally:
        page.remove_listener("request", observe)
    r = json.loads(files["#saveReport"].read_text(encoding="utf-8"))[str(step)]
    path = files["#saveGeometryCsv"]
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert "input_width_px" in reader.fieldnames
        assert {
            "circles": "radius_px",
            "ellipse_fit": "major_diameter_px",
            "polar_lines": "normal_angle_rad",
        }.get(op, "orientation_clockwise_from_x_mod180_deg") in reader.fieldnames
    circle, ellipse, polar = (
        op == k for k in ("circles", "ellipse_fit", "polar_lines")
    )
    geometry = r[
        {
            "circles": "circles",
            "ellipse_fit": "ellipses",
            "polar_lines": "polar_lines",
        }.get(op, "segments")
    ]
    assert len(rows) == len(geometry) == r["examined_count" if polar else "drawn_count"]
    if expected_count is not None:
        assert len(rows) == expected_count
    count_keys = (
        ["contour_count", "eligible_count", "examined_count", "rejected_fit_count"]
        if ellipse
        else ["detected_count", "examined_count"]
        if polar
        else ["detected_count"]
    )
    for i, (row, obj) in enumerate(zip(rows, geometry, strict=True), 1):
        expected = {
            "step": step,
            "object_index": i,
            "input_width_px": r["input_wh"][0],
            "input_height_px": r["input_wh"][1],
            **{key: r[key] for key in count_keys},
            "drawn_count": r["drawn_count"],
            "detail_limit": r["detail_limit"],
            "truncated": int(r["truncated"]),
        }
        if not (ellipse or polar):
            expected["retained_count"] = (
                r["detected_count"] if circle else r["retained_count"]
            )
        if circle:
            for name in ("center", "drawn_center"):
                expected[name + "_x_px"], expected[name + "_y_px"] = obj[name + "_xy"]
            for name in ("radius_px", "diameter_px", "drawn_radius_px"):
                expected[name] = obj[name]
        elif ellipse:
            expected["center_x_px"], expected["center_y_px"] = obj["center_xy"]
            expected["drawn_width_px"], expected["drawn_height_px"] = obj[
                "drawn_size_wh"
            ]
            expected["major_orientation_clockwise_from_x_mod180_deg"] = obj[
                "major_orientation_deg"
            ]
            for name in (
                "contour_points",
                "contour_area_px2",
                "major_diameter_px",
                "minor_diameter_px",
                "minor_major_ratio",
                "drawn_angle_deg",
            ):
                expected[name] = obj[name]
        elif polar:
            expected["drawn"] = int(obj["drawn_start_xy"] is not None)
            for name in ("drawn_start", "drawn_end"):
                expected[name + "_x_px"], expected[name + "_y_px"] = obj[
                    name + "_xy"
                ] or [None, None]
            for name in ("rho_px", "normal_angle_rad", "normal_angle_deg"):
                expected[name] = obj[name]
        else:
            for name in ("start", "end", "drawn_start", "drawn_end"):
                expected[name + "_x_px"], expected[name + "_y_px"] = obj[name + "_xy"]
            expected["length_px"] = obj["length_px"]
            expected["orientation_clockwise_from_x_mod180_deg"] = obj["orientation_deg"]
        assert row.keys() == expected.keys()
        for k, v in expected.items():
            assert (row[k] == "") if v is None else (float(row[k]) == v), (k, row, v)
    assert_geometry_table(page, r)
    return r


def assert_geometry_table(page, report):
    details = page.locator("#geometryTable")
    expect(details).to_be_visible()
    if not details.evaluate("(el) => el.open"):
        page.locator("#geometryTableTitle").click()
    op = report["op"]
    circle, ellipse, polar = (
        op == k for k in ("circles", "ellipse_fit", "polar_lines")
    )
    records = report[
        {
            "circles": "circles",
            "ellipse_fit": "ellipses",
            "polar_lines": "polar_lines",
        }.get(op, "segments")
    ]
    expect(page.locator("#geometryTableTitle")).to_contain_text(f"{len(records)} 个")
    headers = page.locator("#geometryColumns th").all_text_contents()
    assert headers[0] == "编号"
    assert headers[1].endswith("px")
    if polar:
        assert (
            headers[2].endswith("°")
            and headers[3].endswith("rad")
            and headers[4] == "绘制状态"
        )
    else:
        assert headers[2].endswith("px") and headers[3].endswith("px")
        if not circle:
            assert headers[4].endswith("°")

    requests = []

    def observe(request):
        if request.url.endswith("/api/render"):
            requests.append(request.url)

    page.on("request", observe)
    try:
        previous, following = (
            page.locator("#geometryPrev"),
            page.locator("#geometryNext"),
        )
        rows = page.locator("#geometryRows tr")
        expect(previous).to_be_disabled()
        if not records:
            expect(rows).to_have_count(0)
            expect(page.locator("#geometryPage")).to_have_text("0 / 0")
            expect(following).to_be_disabled()
        for start in range(0, len(records), 12):
            end = min(start + 12, len(records))
            expect(rows).to_have_count(end - start)
            expect(page.locator("#geometryPage")).to_contain_text(
                f"{start + 1}–{end} / {len(records)}"
            )
            for offset, record in enumerate(records[start:end]):
                cells = rows.nth(offset).locator("th,td").all_text_contents()
                assert int(cells[0]) == start + offset + 1
                xy = lambda cell: [float(v) for v in cell.split(", ")]  # noqa: E731
                if circle:
                    assert xy(cells[1]) == record["center_xy"]
                    assert float(cells[2]) == record["radius_px"]
                    assert float(cells[3]) == record["diameter_px"]
                elif ellipse:
                    assert xy(cells[1]) == record["center_xy"]
                    assert float(cells[2]) == record["major_diameter_px"]
                    assert float(cells[3]) == record["minor_diameter_px"]
                    angle = record["major_orientation_deg"]
                    assert (
                        cells[4] == "未定义"
                        if angle is None
                        else float(cells[4]) == angle
                    )
                    assert float(cells[5]) == record["minor_major_ratio"]
                    assert float(cells[6]) == record["contour_area_px2"]
                    assert int(cells[7]) == record["contour_points"]
                elif polar:
                    assert float(cells[1]) == record["rho_px"]
                    assert float(cells[2]) == record["normal_angle_deg"]
                    assert float(cells[3]) == record["normal_angle_rad"]
                    if record["drawn_start_xy"] is None:
                        assert cells[4:] == ["未绘制", "—", "—"]
                    else:
                        assert cells[4] == "已绘制"
                        assert xy(cells[5]) == record["drawn_start_xy"]
                        assert xy(cells[6]) == record["drawn_end_xy"]
                else:
                    assert xy(cells[1]) == record["start_xy"]
                    assert xy(cells[2]) == record["end_xy"]
                    assert float(cells[3]) == record["length_px"]
                    expected = record["orientation_deg"]
                    assert (
                        cells[4] == "未定义"
                        if expected is None
                        else float(cells[4]) == expected
                    )
            if end < len(records):
                expect(following).to_be_enabled()
                following.focus()
                following.press("Enter")
            else:
                expect(following).to_be_disabled()
        if len(records) > 12:
            expect(previous).to_be_focused()
            for _ in range((len(records) - 1) // 12):
                previous.press("Enter")
            expect(previous).to_be_disabled()
            expect(rows.first.locator("th")).to_have_text("1")
            expect(following).to_be_focused()
        assert not requests, requests
    finally:
        page.remove_listener("request", observe)


def edit_and_assert_invalidated(page, field, value):
    # Inspect synchronously within the same input event: even before the
    # async render has finished, the old export handler is gone.
    invalidated = page.locator(field).evaluate(
        """(field, value) => {
          field.value = value;
          field.dispatchEvent(new Event(field.tagName === 'SELECT' ? 'change' : 'input', {bubbles:true}));
          const csv = document.getElementById('saveGeometryCsv');
          const table = document.getElementById('geometryTable');
          const prev = document.getElementById('geometryPrev');
          const next = document.getElementById('geometryNext');
          return csv.hidden && csv.disabled && !csv.onclick && table.hidden &&
            !document.getElementById('geometryRows').children.length &&
            prev.disabled && !prev.onclick && next.disabled && !next.onclick;
        }""",
        value,
    )
    assert invalidated
