"""Read actual batch sidecars without rerunning OpenCV."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from operators import OPS
from runtime import png

ROOT = Path(__file__).resolve().parents[1]
PARAMS = {
    "circles": dict(min_r=24, max_r=56, spacing=70, edge=60, votes=20),
    "lines": dict(votes=15, length=20, gap=5),
    "lsd": dict(length=20, angle=22.5, count=2),
}


def run(script, *args):
    return subprocess.run([sys.executable, ROOT / script, *args], capture_output=True)


def export(manifest, target, *args):
    return run("summarize_batch.py", manifest, target, "--geometry", *args)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def manifest(folder, rows):
    path = folder / "manifest.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def row(name, *, status="ok", report=True):
    return {
        "input": name,
        "status": status,
        **({"report": name + ".report.json"} if report else {}),
    }


def put_report(folder, name, report):
    (folder / (name + ".report.json")).write_text(json.dumps(report), encoding="utf-8")


def scene(op, shift):
    a = np.zeros((240, 320), np.uint8)
    if op == "circles":
        cv2.circle(a, (70 + shift, 85), 31, 255, -1)
        cv2.circle(a, (225, 155), 46 - shift, 255, -1)
    else:
        cv2.line(a, (15, 20), (200, 20 + shift), 255, 4)
        cv2.line(a, (20, 55), (100, 135), 255, 4)
        cv2.line(a, (180, 50), (180, 140), 255, 4)
    return a


def assert_object(rec, obj, op):
    mapping = {
        "circles": {
            "center_xy": ["center_x_px", "center_y_px"],
            "radius_px": ["radius_px"],
            "diameter_px": ["diameter_px"],
            "drawn_center_xy": ["drawn_center_x_px", "drawn_center_y_px"],
            "drawn_radius_px": ["drawn_radius_px"],
        },
        "line": {
            "start_xy": ["start_x_px", "start_y_px"],
            "end_xy": ["end_x_px", "end_y_px"],
            "length_px": ["length_px"],
            "orientation_deg": ["orientation_clockwise_from_x_mod180_deg"],
            "drawn_start_xy": ["drawn_start_x_px", "drawn_start_y_px"],
            "drawn_end_xy": ["drawn_end_x_px", "drawn_end_y_px"],
        },
    }
    for key, columns in mapping["circles" if op == "circles" else "line"].items():
        values = obj[key] if isinstance(obj[key], list) else [obj[key]]
        for col, val in zip(columns, values, strict=True):
            assert float(rec[col]) == val


@pytest.mark.parametrize("op", PARAMS)
def test_actual_batch_reports_geometry_parity(tmp_path, op):
    source, target = tmp_path / "输入", tmp_path / "输出"
    (source / "组").mkdir(parents=True)
    image_names = ["@零件.png", "组/第二.png"]
    for name, shift in zip(image_names, [0, 12], strict=True):
        (source / name).write_bytes(png(scene(op, shift)))
    (source / "空.png").write_bytes(png(np.zeros((240, 320), np.uint8)))
    (source / "坏.png").write_bytes(b"broken")
    recipe = tmp_path / "recipe.json"
    params = {p["key"]: p["default"] for p in OPS[op]["params"]}
    params.update(PARAMS[op])
    recipe.write_text(
        json.dumps(
            {
                "version": 1,
                "steps": [
                    {"op": op, "enabled": False, "params": params},
                    {"op": op, "enabled": True, "params": params},
                ],
            }
        )
    )
    command = ("batch.py", recipe, source, target, "--reports")
    assert run(*command).returncode == 1
    dest = tmp_path / "几何.csv"
    assert export(target / "manifest.jsonl", dest).returncode == 1
    rows = read_csv(dest)
    for name in image_names:
        report = json.loads((target / (name + ".report.json")).read_text())["2"]
        selected = [
            r
            for r in rows
            if r["input"] == ("'" + name if name.startswith("@") else name)
        ]
        objects = report["circles" if op == "circles" else "segments"]
        assert len(selected) == len(objects) > 0
        for i, (r, obj) in enumerate(zip(selected, objects, strict=True), 1):
            assert r["state"] == "object" and r["batch_status"] == "ok"
            assert r["op"] == op and r["step"] == "2" and int(r["object_index"]) == i
            assert r["input_width_px"] == "320" and r["input_height_px"] == "240"
            for k in ("detected_count", "drawn_count", "detail_limit", "truncated"):
                assert int(r[k]) == report[k]
            assert int(r["retained_count"]) == report.get(
                "retained_count", report["detected_count"]
            )
            assert r["filtered_count"] == (
                str(report["filtered_count"]) if op == "lsd" else ""
            )
            assert_object(r, obj, op)
    empty = next(r for r in rows if r["input"] == "空.png")
    assert empty["state"] == "no_objects" and empty["drawn_count"] == "0"
    assert empty["object_index"] == "" and empty["reason"]
    failed = next(r for r in rows if r["input"] == "坏.png")
    assert failed["state"] == "not_run" and failed["batch_status"] == "error"
    original = dest.read_bytes()
    assert export(target / "manifest.jsonl", dest).returncode == 2
    assert dest.read_bytes() == original
    # Repeating batch can create a separate manifest of skipped old artifacts.
    assert run(*command).returncode == 1
    replay = tmp_path / "replay.csv"
    assert export(target / "manifest-2.jsonl", replay).returncode == 1
    assert all(
        r["state"] == "not_run" and not r["object_index"] for r in read_csv(replay)
    )


def circle_report():
    return dict(
        op="circles",
        input_wh=[20, 30],
        detected_count=1,
        drawn_count=1,
        detail_limit=300,
        truncated=False,
        circles=[
            dict(
                center_xy=[8.2, 9.5],
                radius_px=3.1,
                diameter_px=6.2,
                drawn_center_xy=[8, 10],
                drawn_radius_px=3,
            )
        ],
    )


def line_report():
    return dict(
        op="lines",
        input_wh=[20, 30],
        detected_count=1,
        retained_count=1,
        drawn_count=1,
        detail_limit=500,
        truncated=False,
        segments=[
            dict(
                start_xy=[1, 1],
                end_xy=[1, 1],
                length_px=0,
                orientation_deg=None,
                drawn_start_xy=[1, 1],
                drawn_end_xy=[1, 1],
            )
        ],
    )


def test_row_states_and_multistep(tmp_path):
    names = ["missing", "invalid", "unsupported", "multi", "unrequested", "skipped"]
    m = manifest(
        tmp_path,
        [
            *(row(n) for n in names[:4]),
            row("unrequested", report=False),
            row("skipped", status="skipped"),
            row("../unsafe"),
        ],
    )
    put_report(tmp_path, "invalid", {"1": {**circle_report(), "drawn_count": 2}})
    put_report(tmp_path, "unsupported", {"1": {"op": "mask_metrics", "iou": 0.5}})
    put_report(tmp_path, "multi", {"2": circle_report(), "3": line_report()})
    put_report(tmp_path, "skipped", {"1": circle_report()})
    dest = tmp_path / "summary.csv"
    assert export(m, dest).returncode == 1
    rows = read_csv(dest)
    assert [r["state"] for r in rows] == [
        "report_missing",
        "report_invalid",
        "no_geometry",
        "object",
        "object",
        "not_requested",
        "not_run",
        "report_invalid",
    ]
    c, line = [r for r in rows if r["input"] == "multi"]
    assert (c["step"], line["step"], c["op"], line["op"]) == (
        "2",
        "3",
        "circles",
        "lines",
    )
    assert c["center_x_px"] == "8.2" and c["length_px"] == ""
    assert line["center_x_px"] == "" and line["length_px"] == "0"
    assert line["orientation_clockwise_from_x_mod180_deg"] == ""
    assert export(m, tmp_path / "bad.csv", "--metric", "2:iou").returncode == 2


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["circles"][0].update(radius_px=True),
        lambda r: r["circles"][0].update(center_xy=["=formula", 10]),
        lambda r: r["circles"][0].update(drawn_center_xy=[0.25, 0]),
        lambda r: r["circles"][0].update(diameter_px=float("inf")),
        lambda r: r["circles"][0].update(radius_px=10**400),
        lambda r: r.update(truncated="false"),
        lambda r: r.update(detail_limit=301),
        lambda r: r.update(detected_count=-1),
    ],
)
def test_invalid_record_not_emitted(tmp_path, mutate):
    report = circle_report()
    mutate(report)
    put_report(tmp_path, "invalid", {"1": report, "2": line_report()})
    m = manifest(tmp_path, [row("invalid")])
    dest = tmp_path / "summary.csv"
    assert export(m, dest).returncode == 1
    rows = read_csv(dest)
    # Invalid step produces no partial or invented measurements.
    assert rows[0]["state"] == "report_invalid" and rows[0]["object_index"] == ""
    # Nonfinite JSON invalidates the whole sidecar before any step is read.
    if len(rows) > 1:
        assert rows[1]["op"] == "lines" and rows[1]["state"] == "object"


def test_linked_report_and_malformed_manifest(tmp_path):
    root = tmp_path / "results"
    root.mkdir()
    put_report(tmp_path, "external", {"1": circle_report()})
    try:
        (root / "img.report.json").symlink_to(tmp_path / "external.report.json")
    except OSError as exc:
        pytest.skip(str(exc))
    m = manifest(root, [row("img")])
    dest = tmp_path / "summary.csv"
    assert export(m, dest).returncode == 1
    assert read_csv(dest)[0]["state"] == "report_invalid"
    with m.open("a") as f:
        f.write("{\n")
    dest2 = tmp_path / "bad.csv"
    assert export(m, dest2).returncode == 2 and not dest2.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"filtered_count": 0},
        {"retained_count": 4},
        {"detail_limit": 0},
        {"detail_limit": 501},
        {"truncated": False},
    ],
)
def test_lsd_inconsistent_counts(tmp_path, change):
    rec = line_report()["segments"][0]
    report = {
        **line_report(),
        "op": "lsd",
        "segments": [rec],
        "detected_count": 3,
        "retained_count": 2,
        "filtered_count": 1,
        "detail_limit": 1,
        "truncated": True,
        **change,
    }
    put_report(tmp_path, "bad", {"1": report})
    dest = tmp_path / "table.csv"
    assert export(manifest(tmp_path, [row("bad")]), dest).returncode == 1
    assert read_csv(dest)[0]["state"] == "report_invalid"


def test_valid_first_object_is_not_emitted_if_later_object_invalid(tmp_path):
    report = circle_report()
    report.update(detected_count=2, drawn_count=2)
    report["circles"].append({**report["circles"][0], "center_xy": [1]})
    put_report(tmp_path, "bad", {"1": report})
    dest = tmp_path / "table.csv"
    assert export(manifest(tmp_path, [row("bad")]), dest).returncode == 1
    (result,) = read_csv(dest)
    assert result["state"] == "report_invalid" and result["object_index"] == ""


EXT_PARAMS = {
    "ellipse_fit": dict(level=127, area=120, limit=1),
    "polar_lines": dict(rho_step=1, theta_step=1, votes=55, maximum=50),
}


def extended_scene(op, shift=0):
    a = np.zeros((240, 320), np.uint8)
    if op == "ellipse_fit":
        cv2.ellipse(a, (90 + shift, 100), (48, 25), 30, 0, 360, 255, -1)
        cv2.ellipse(a, (235, 155), (36, 15), 110, 0, 360, 255, -1)
    else:
        cv2.line(a, (25, 40 + shift), (300, 40 + shift), 255, 2)
        cv2.line(a, (60, 65), (60, 225), 255, 2)
        cv2.line(a, (125, 70), (275, 220), 255, 2)
    return a


def extended_recipe(tmp_path, op, **updates):
    path = tmp_path / "recipe.json"
    params = {**EXT_PARAMS[op], **updates}
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "steps": [
                    {"op": op, "enabled": False, "params": params},
                    {"op": op, "enabled": True, "params": params},
                ],
            }
        )
    )
    return path


def check_extended_row(r, obj, op):
    ellipse = op == "ellipse_fit"
    if ellipse:
        mapping = {
            "contour_points": ["contour_points"],
            "contour_area_px2": ["contour_area_px2"],
            "center_xy": ["center_x_px", "center_y_px"],
            "major_diameter_px": ["major_diameter_px"],
            "minor_diameter_px": ["minor_diameter_px"],
            "major_orientation_deg": ["major_orientation_clockwise_from_x_mod180_deg"],
            "minor_major_ratio": ["minor_major_ratio"],
            "drawn_size_wh": ["drawn_width_px", "drawn_height_px"],
            "drawn_angle_deg": ["drawn_angle_deg"],
        }
    else:
        mapping = {
            "rho_px": ["rho_px"],
            "normal_angle_rad": ["normal_angle_rad"],
            "normal_angle_deg": ["normal_angle_deg"],
            "drawn_start_xy": ["drawn_start_x_px", "drawn_start_y_px"],
            "drawn_end_xy": ["drawn_end_x_px", "drawn_end_y_px"],
        }
        assert int(r["drawn"]) == (obj["drawn_start_xy"] is not None)
    for key, columns in mapping.items():
        value = obj[key]
        values = value if isinstance(value, list) else [value] * len(columns)
        for col, val in zip(columns, values, strict=True):
            if val is None:
                assert r[col] == ""
            else:
                assert float(r[col]) == val
    assert r["radius_px"] == r["length_px"] == r["start_x_px"] == ""
    assert r["retained_count"] == r["filtered_count"] == ""


@pytest.mark.parametrize("op", EXT_PARAMS)
def test_extended_native_batch_report_csv_parity(tmp_path, op):
    source, target = tmp_path / "输入", tmp_path / "输出"
    (source / "组").mkdir(parents=True)
    for name, shift in [("@件.png", 0), ("组/第二.png", 8)]:
        (source / name).write_bytes(png(extended_scene(op, shift)))
    (source / "空.png").write_bytes(png(np.zeros((240, 320), np.uint8)))
    (source / "坏.png").write_bytes(b"broken")
    recipe = extended_recipe(tmp_path, op)
    cmd = ("batch.py", recipe, source, target, "--reports")
    assert run(*cmd).returncode == 1
    dest = tmp_path / "几何.csv"
    assert export(target / "manifest.jsonl", dest).returncode == 1
    rows = read_csv(dest)
    isellipse = op == "ellipse_fit"
    for name in ["@件.png", "组/第二.png"]:
        report = json.loads((target / (name + ".report.json")).read_text())["2"]
        selected = [
            r
            for r in rows
            if r["input"] == ("'" + name if name.startswith("@") else name)
        ]
        objects = report["ellipses" if isellipse else "polar_lines"]
        assert len(selected) == len(objects) > 0
        for i, (r, obj) in enumerate(zip(selected, objects, strict=True), 1):
            assert r["state"] == "object" and r["op"] == op and r["step"] == "2"
            assert int(r["object_index"]) == i
            for key in ("examined_count", "drawn_count", "detail_limit", "truncated"):
                assert int(r[key]) == report[key]
            counts = (
                ("contour_count", "eligible_count", "rejected_fit_count")
                if isellipse
                else ("detected_count",)
            )
            for k in counts:
                assert int(r[k]) == report[k]
            check_extended_row(r, obj, op)
        if isellipse:
            assert (
                selected[0]["truncated"] == "1" and selected[0]["detected_count"] == ""
            )
        else:
            assert any(float(r["rho_px"]) < 0 for r in selected)
    empty = next(r for r in rows if r["input"] == "空.png")
    assert (
        empty["state"] == "no_objects"
        and empty["examined_count"] == empty["drawn_count"] == "0"
    )
    assert next(r for r in rows if r["input"] == "坏.png")["state"] == "not_run"
    assert run(*cmd).returncode == 1
    skipped = tmp_path / "skipped.csv"
    assert export(target / "manifest-2.jsonl", skipped).returncode == 1
    assert all(
        r["state"] == "not_run" and not r["object_index"] for r in read_csv(skipped)
    )


def test_extended_batch_with_controlled_invalid_fits_and_outside_peaks(
    tmp_path, monkeypatch
):
    # Exercise the real batch CLI entry point, forcing only native detector
    # edge cases whose existence otherwise depends on OpenCV build/version.
    import batch

    source = tmp_path / "src"
    source.mkdir()
    (source / "part.png").write_bytes(png(extended_scene("ellipse_fit")))
    for mode in ("rejected", "round", "polar"):
        target = tmp_path / mode
        if mode == "polar":
            op = "polar_lines"
            monkeypatch.setattr(
                cv2,
                "HoughLines",
                lambda *args: np.float32(
                    [
                        [[10, 0]],
                        [[321, 0]],
                        [[-5, 0]],
                    ]
                ),
            )
            recipe = extended_recipe(tmp_path, op, maximum=3)
        else:
            op = "ellipse_fit"
            if mode == "round":
                fits = iter(
                    [((float("nan"), 20), (30, 20), 10), ((120, 120), (64, 64), 50)]
                )
                monkeypatch.setattr(cv2, "fitEllipse", lambda *args: next(fits))
            else:
                monkeypatch.setattr(
                    cv2, "fitEllipse", lambda *args: ((20, 20), (0, 20), 0)
                )
            recipe = extended_recipe(tmp_path, op, limit=2)
        monkeypatch.setattr(
            sys,
            "argv",
            ["batch.py", str(recipe), str(source), str(target), "--reports"],
        )
        assert batch.main() == 0
        dest = tmp_path / (mode + ".csv")
        assert export(target / "manifest.jsonl", dest).returncode == 0
        rows = read_csv(dest)
        report = json.loads((target / "part.png.report.json").read_text())["2"]
        if mode == "rejected":
            (r,) = rows
            assert r["state"] == "all_rejected" and r["object_index"] == ""
            assert (
                r["rejected_fit_count"] == r["examined_count"] == "2"
                and r["drawn_count"] == "0"
            )
        elif mode == "round":
            (r,) = rows
            assert r["state"] == "object" and r["rejected_fit_count"] == "1"
            assert r["major_orientation_clockwise_from_x_mod180_deg"] == ""
            check_extended_row(r, report["ellipses"][0], op)
        else:
            assert [r["drawn"] for r in rows] == ["1", "0", "0"]
            assert all(
                r["examined_count"] == "3" and r["drawn_count"] == "1" for r in rows
            )
            assert all(r["state"] == "object" for r in rows)
            assert rows[1]["reason"] and rows[2]["rho_px"] == "-5.0"
            for r, obj in zip(rows, report["polar_lines"], strict=True):
                check_extended_row(r, obj, op)


def ellipse_report():
    return dict(
        op="ellipse_fit",
        input_wh=[20, 30],
        contour_count=1,
        eligible_count=1,
        examined_count=1,
        drawn_count=1,
        rejected_fit_count=0,
        detail_limit=1,
        truncated=False,
        ellipses=[
            dict(
                contour_points=20,
                contour_area_px2=40.5,
                center_xy=[8.2, 9.5],
                major_diameter_px=12.0,
                minor_diameter_px=6.0,
                major_orientation_deg=120,
                minor_major_ratio=0.5,
                drawn_size_wh=[6.0, 12.0],
                drawn_angle_deg=30.0,
            )
        ],
    )


def polar_report():
    return dict(
        op="polar_lines",
        input_wh=[20, 30],
        detected_count=2,
        examined_count=2,
        drawn_count=1,
        detail_limit=2,
        truncated=False,
        polar_lines=[
            dict(
                rho_px=10.0,
                normal_angle_rad=0.0,
                normal_angle_deg=0.0,
                drawn_start_xy=[10, 0],
                drawn_end_xy=[10, 29],
            ),
            dict(
                rho_px=-1.0,
                normal_angle_rad=0.0,
                normal_angle_deg=0.0,
                drawn_start_xy=None,
                drawn_end_xy=None,
            ),
        ],
    )


@pytest.mark.parametrize(
    "make,change",
    [
        (ellipse_report, lambda r: r.update(rejected_fit_count=1)),
        (ellipse_report, lambda r: r.update(detail_limit=61)),
        (ellipse_report, lambda r: r["ellipses"][0].update(major_orientation_deg=None)),
        (ellipse_report, lambda r: r["ellipses"][0].update(minor_major_ratio=0.4)),
        (ellipse_report, lambda r: r["ellipses"][0].update(drawn_size_wh=[0, 12])),
        (ellipse_report, lambda r: r["ellipses"][0].update(drawn_angle_deg="bad")),
        (polar_report, lambda r: r.update(drawn_count=2)),
        (polar_report, lambda r: r.update(examined_count=3)),
        (polar_report, lambda r: r["polar_lines"][1].update(drawn_end_xy=[0, 0])),
        (polar_report, lambda r: r["polar_lines"][1].pop("drawn_end_xy")),
        (polar_report, lambda r: r["polar_lines"][0].update(normal_angle_deg=90)),
        (polar_report, lambda r: r["polar_lines"][0].update(drawn_end_xy=[20, 29])),
    ],
)
def test_extended_invalid_step_no_partial_rows(tmp_path, make, change):
    report = make()
    change(report)
    put_report(tmp_path, "bad", {"1": report, "2": line_report()})
    dest = tmp_path / "table.csv"
    assert export(manifest(tmp_path, [row("bad")]), dest).returncode == 1
    first, second = read_csv(dest)
    assert first["state"] == "report_invalid" and first["op"] == report["op"]
    assert first["object_index"] == "" and first["reason"]
    assert second["state"] == "object" and second["op"] == "lines"


def test_extended_columns_are_appended_to_existing_schema(tmp_path):
    m = manifest(tmp_path, [row("empty", report=False)])
    dest = tmp_path / "headers.csv"
    assert export(m, dest).returncode == 0
    fields = list(read_csv(dest)[0])
    assert fields[:32] == [
        "input",
        "batch_status",
        "step",
        "op",
        "object_index",
        "state",
        "reason",
        "input_width_px",
        "input_height_px",
        "detected_count",
        "retained_count",
        "filtered_count",
        "drawn_count",
        "detail_limit",
        "truncated",
        "center_x_px",
        "center_y_px",
        "radius_px",
        "diameter_px",
        "drawn_center_x_px",
        "drawn_center_y_px",
        "drawn_radius_px",
        "start_x_px",
        "start_y_px",
        "end_x_px",
        "end_y_px",
        "length_px",
        "orientation_clockwise_from_x_mod180_deg",
        "drawn_start_x_px",
        "drawn_start_y_px",
        "drawn_end_x_px",
        "drawn_end_y_px",
    ]
    assert len(fields) == len(set(fields))
    assert "examined_count" in fields[32:] and "drawn" in fields[32:]


def chessboard_report():
    return dict(
        op="chessboard_corners",
        input_wh=[320, 240],
        pattern_inner_cols_rows=[3, 3],
        expected_corners=9,
        detected_corners=9,
        found=True,
        status="ok",
        refinement="subpixel",
        corners_xy=[
            [20.125 + (i % 3) * 20.25, 40.5 + (i // 3) * 21.125] for i in range(9)
        ],
    )


def test_real_batch_chessboard_points_no_hit_and_skips(tmp_path):
    from sample import chessboard

    source, target = tmp_path / "source", tmp_path / "target"
    (source / "组").mkdir(parents=True)
    names = ["@校准.png", "组/旋转.png"]
    (source / names[0]).write_bytes(png(chessboard()))
    (source / names[1]).write_bytes(
        png(cv2.rotate(chessboard(), cv2.ROTATE_90_CLOCKWISE))
    )
    (source / "blank.png").write_bytes(png(np.zeros((240, 320), np.uint8)))
    (source / "bad.png").write_bytes(b"invalid")
    recipe = tmp_path / "board.json"
    p = dict(cols=9, rows=6, refine="亚像素")
    recipe.write_text(
        json.dumps(
            {
                "version": 1,
                "steps": [
                    {"op": "grayscale", "enabled": True, "params": {}},
                    {"op": "chessboard_corners", "enabled": True, "params": p},
                ],
            }
        )
    )
    command = ("batch.py", recipe, source, target, "--reports")
    assert run(*command).returncode == 1
    dest = tmp_path / "board.csv"
    assert export(target / "manifest.jsonl", dest).returncode == 1
    results = read_csv(dest)
    for name in names:
        report = json.loads((target / (name + ".report.json")).read_text())["2"]
        selected = [
            r
            for r in results
            if r["input"] == ("'" + name if name.startswith("@") else name)
        ]
        assert len(selected) == 54 == report["detected_corners"]
        for i, (r, xy) in enumerate(zip(selected, report["corners_xy"], strict=True)):
            assert (
                r["step"] == "2"
                and r["op"] == "chessboard_corners"
                and r["state"] == "object"
            )
            assert int(r["object_index"]) == int(r["point_index"]) == i + 1
            assert (
                int(r["detection_row_index"]) == i // 9 + 1
                and int(r["detection_col_index"]) == i % 9 + 1
            )
            assert [
                float(r[k]) for k in ("input_width_px", "input_height_px")
            ] == report["input_wh"]
            assert [
                int(r[k])
                for k in (
                    "pattern_inner_cols",
                    "pattern_inner_rows",
                    "expected_corners",
                    "detected_corners",
                )
            ] == [9, 6, 54, 54]
            assert [float(r["x_px"]), float(r["y_px"])] == xy
            assert (
                r["chessboard_status"] == "ok"
                and r["refinement"] == report["refinement"]
            )
            assert all(
                r[k] == ""
                for k in (
                    "drawn_count",
                    "detected_count",
                    "truncated",
                    "center_x_px",
                    "rho_px",
                )
            )
    blank = next(r for r in results if r["input"] == "blank.png")
    assert (
        blank["state"] == "no_objects"
        and blank["expected_corners"] == "54"
        and blank["detected_corners"] == "0"
    )
    assert (
        blank["chessboard_status"] == "not_found"
        and blank["refinement"] == "not_available"
    )
    assert not blank["point_index"] and not blank["x_px"] and not blank["object_index"]
    assert next(r for r in results if r["input"] == "bad.png")["state"] == "not_run"
    original = dest.read_bytes()
    assert (
        export(target / "manifest.jsonl", dest).returncode == 2
        and dest.read_bytes() == original
    )
    # A repeated execution skips old successful images and must not reopen their sidecars.
    assert run(*command).returncode == 1
    skipped = tmp_path / "skipped.csv"
    assert export(target / "manifest-2.jsonl", skipped).returncode == 1
    assert all(
        r["state"] == "not_run" and not r["point_index"] for r in read_csv(skipped)
    )
    # A valid but incorrect pattern on both real boards is not an invalid report.
    p.update(cols=10, rows=7)
    recipe.write_text(
        json.dumps(
            {
                "version": 1,
                "steps": [{"op": "chessboard_corners", "enabled": True, "params": p}],
            }
        )
    )
    wrong = tmp_path / "wrong"
    assert run("batch.py", recipe, source, wrong, "--reports").returncode == 1
    wrong_csv = tmp_path / "wrong.csv"
    assert export(wrong / "manifest.jsonl", wrong_csv).returncode == 1
    no_hits = [r for r in read_csv(wrong_csv) if r["batch_status"] == "ok"]
    assert len(no_hits) == 3 and all(
        r["state"] == "no_objects"
        and r["expected_corners"] == "70"
        and r["detected_corners"] == "0"
        and not r["x_px"]
        for r in no_hits
    )


def test_chessboard_malformed_whole_step_and_legacy_fields(tmp_path):
    def invalid_point(report, xy):
        report["corners_xy"][-1] = xy

    bad_changes = [
        lambda r: r.update(found=False),
        lambda r: r.update(status="not_found"),
        lambda r: r.update(expected_corners=8),
        lambda r: r.update(detected_corners=8),
        lambda r: r.update(corners_xy=r["corners_xy"][:-1], detected_corners=8),
        lambda r: r.update(pattern_inner_cols_rows=[2, 3]),
        lambda r: r.update(input_wh=[4096, 4096]),
        lambda r: r.update(refinement="=1+1"),
        lambda r: r.update(found="true"),
        lambda r: invalid_point(r, [True, 1]),
        lambda r: invalid_point(r, [float("inf"), 1]),
        lambda r: invalid_point(r, [320, 1]),
        lambda r: invalid_point(r, [1, -1]),
        lambda r: invalid_point(r, ["@formula", 1]),
    ]
    inputs = []
    for i, change in enumerate(bad_changes):
        report = chessboard_report()
        change(report)
        name = f"bad-{i}.png"
        put_report(tmp_path, name, {"1": report, "2": line_report()})
        inputs.append(row(name))
    dest = tmp_path / "mixed.csv"
    assert export(manifest(tmp_path, inputs), dest).returncode == 1
    results = read_csv(dest)
    assert all(
        r["state"] == "report_invalid"
        and not r["point_index"]
        and not r["object_index"]
        for r in results
        if r["step"] in ("", "1")
    )
    # The Inf sidecar is rejected during parsing; all other reports retain their valid step.
    valid_lines = [r for r in results if r["step"] == "2"]
    assert len(valid_lines) == len(bad_changes) - 1
    assert all(
        r["op"] == "lines" and r["state"] == "object" and not r["point_index"]
        for r in valid_lines
    )
    fields = list(results[0])
    assert fields[32:49] == [
        "contour_count",
        "eligible_count",
        "examined_count",
        "rejected_fit_count",
        "contour_points",
        "contour_area_px2",
        "major_diameter_px",
        "minor_diameter_px",
        "major_orientation_clockwise_from_x_mod180_deg",
        "minor_major_ratio",
        "drawn_width_px",
        "drawn_height_px",
        "drawn_angle_deg",
        "rho_px",
        "normal_angle_rad",
        "normal_angle_deg",
        "drawn",
    ]
    assert fields[49:] == [
        "point_index",
        "detection_row_index",
        "detection_col_index",
        "pattern_inner_cols",
        "pattern_inner_rows",
        "expected_corners",
        "detected_corners",
        "x_px",
        "y_px",
        "chessboard_status",
        "refinement",
    ]
