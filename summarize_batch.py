"""把 batch.py 的一次运行整理为 UTF-8 CSV 长表，不重跑配方。"""

import argparse
import csv
import json
import math
import os
import re
import unicodedata
from pathlib import Path, PureWindowsPath

HEADER = ("input", "batch_status", "step", "field", "state", "value", "reason")
GEOMETRY_COMMON = (
    "input_width_px",
    "input_height_px",
    "detected_count",
    "retained_count",
    "filtered_count",
    "drawn_count",
    "detail_limit",
    "truncated",
)
CIRCLE_FIELDS = (
    "center_x_px",
    "center_y_px",
    "radius_px",
    "diameter_px",
    "drawn_center_x_px",
    "drawn_center_y_px",
    "drawn_radius_px",
)
LINE_FIELDS = (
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
)
EXTENDED_FIELDS = (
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
)
CHESSBOARD_FIELDS = (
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
)
GEOMETRY_HEADER = (
    "input",
    "batch_status",
    "step",
    "op",
    "object_index",
    "state",
    "reason",
    *GEOMETRY_COMMON,
    *CIRCLE_FIELDS,
    *LINE_FIELDS,
    *EXTENDED_FIELDS,
    *CHESSBOARD_FIELDS,
)
STEP = re.compile(r"[1-9][0-9]*\Z")
METRIC = re.compile(r"([1-9][0-9]*):([A-Za-z_][A-Za-z_0-9]*)\Z")


def metric_selector(text):
    m = METRIC.fullmatch(text)
    if not m:
        raise argparse.ArgumentTypeError("指标格式为 步骤号:字段，例如 2:iou")
    return m.groups()


def cell(v):
    if not isinstance(v, str):
        return v
    # Match the defensive policy of the browser scan CSV: quoting a CSV cell
    # alone does not force a spreadsheet to interpret the value as text.
    i = 0
    while i < len(v) and (v[i].isspace() or unicodedata.category(v[i]) in ("Cf", "Cc")):
        i += 1
    if v.startswith(("\t", "\n", "\r")) or v[i : i + 1] in (
        "=",
        "+",
        "-",
        "@",
        "＝",
        "＋",
        "－",
        "＠",
    ):
        return "'" + v
    return v


def unique_object(pairs):
    """Reject ambiguous JSON instead of silently keeping the last occurrence."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON 对象含重复字段")
        result[key] = value
    return result


def link(p):
    return p.is_symlink() or getattr(p, "is_junction", lambda: False)()


def finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("报告含非有限数值")
    return value


def load_report(root, name, relative):
    if not isinstance(relative, str) or relative != name + ".report.json":
        raise ValueError("报告路径与输入名称不匹配")
    p = root
    for part in relative.split("/"):
        if (
            part in ("", ".", "..")
            or "\\" in part
            or ":" in part
            or PureWindowsPath(part).is_reserved()
        ):
            raise ValueError("报告路径不是可移植的相对路径")
        p = p / part
        if link(p) or p.resolve() != p:
            raise ValueError("报告路径不能经过链接或重定向目录")
    if not p.exists():
        raise FileNotFoundError("报告文件不存在")
    if not p.is_file():
        raise ValueError("报告不是普通文件")
    with p.open("rb") as f:
        data = f.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("报告超过 16 MiB")
    obj = json.loads(
        data.decode("utf-8"),
        parse_constant=finite_float,
        parse_float=finite_float,
        object_pairs_hook=unique_object,
    )
    if not isinstance(obj, dict) or not all(
        STEP.fullmatch(k) and isinstance(d, dict) for k, d in obj.items()
    ):
        raise ValueError("报告应按从 1 开始的步骤号组织字段")
    return obj


def report_for_row(row, root):
    """Shared status and checked path handling; never reopen stale skipped reports."""
    if row["status"] != "ok":
        return None, "not_run", row.get("reason", "")
    if "report" not in row:
        return None, "not_requested", "此批次未指定 --reports"
    try:
        return load_report(root, row["input"], row["report"]), "", ""
    except FileNotFoundError as exc:
        return None, "report_missing", str(exc)
    except (ValueError, OSError, RuntimeError) as exc:
        return None, "report_invalid", str(exc)


def measurements(row, root, selectors):
    """Yield (step, field, state, value, reason)."""
    report, state, reason = report_for_row(row, root)
    if report is None:
        yield "", "", state, "", reason
        return
    pairs = selectors or ((k, f) for k, fields in report.items() for f in fields)
    emitted = False
    for step, field in pairs:
        fields = report.get(step, {})
        v = fields.get(field)
        if field not in fields:
            state = "missing"
        elif v is None:
            state = "null"
        elif type(v) in (int, float):
            state = "number"
        elif selectors:
            state = "non_numeric"
        else:
            continue
        yield step, field, state, v if state == "number" else "", ""
        emitted = True
    if not emitted:
        yield "", "", "no_metrics", "", ""


def number(v, *, integer=False, minimum=None, maximum=None):
    # bool is not a measurement. Limit to values representable as finite doubles
    # (including CSV readers that interpret integers as doubles).
    if type(v) not in ((int,) if integer else (int, float)):
        raise ValueError("几何字段类型错误")
    try:
        finite = math.isfinite(v)
    except OverflowError:
        finite = False
    if (
        not finite
        or (minimum is not None and v < minimum)
        or (maximum is not None and v > maximum)
    ):
        raise ValueError("几何数值超出范围")
    return v


def pair(v, *, integer=False, minimum=None):
    if not isinstance(v, list) or len(v) != 2:
        raise ValueError("几何坐标或尺寸必须含两个数值")
    return [number(n, integer=integer, minimum=minimum) for n in v]


def geometry_objects(op, report):
    """Validate complete step before emitting anything. Never infer missing geometry."""
    circle = op == "circles"
    records = report.get("circles" if circle else "segments")
    width, height = pair(report.get("input_wh"), integer=True, minimum=1)
    detected = number(report.get("detected_count"), integer=True, minimum=0)
    retained = (
        detected
        if circle
        else number(report.get("retained_count"), integer=True, minimum=0)
    )
    drawn = number(report.get("drawn_count"), integer=True, minimum=0)
    limit = number(
        report.get("detail_limit"),
        integer=True,
        minimum=1,
        maximum=300 if circle else 500,
    )
    truncated = report.get("truncated")
    if (
        not isinstance(records, list)
        or type(truncated) is not bool
        or not 0 <= retained <= detected
        or drawn != min(retained, limit)
        or drawn != len(records)
        or truncated != (retained > limit)
        or (op == "lines" and retained != detected)
        or (op == "circles" and limit != 300)
        or (op == "lines" and limit != 500)
    ):
        raise ValueError("几何记录数、保留数或绘制上限不一致")
    filtered = ""
    if op == "lsd":
        filtered = number(report.get("filtered_count"), integer=True, minimum=0)
        if filtered != detected - retained:
            raise ValueError("LSD 过滤数不一致")
    common = (width, height, detected, retained, filtered, drawn, limit, int(truncated))
    values = []
    for obj in records:
        if not isinstance(obj, dict):
            raise ValueError("几何记录必须是对象")
        if circle:
            data = [
                *pair(obj.get("center_xy")),
                number(obj.get("radius_px"), minimum=0),
                number(obj.get("diameter_px"), minimum=0),
                *pair(obj.get("drawn_center_xy"), integer=True),
                number(obj.get("drawn_radius_px"), integer=True, minimum=0),
            ]
            values.append((*data, *("",) * len(LINE_FIELDS)))
        else:
            length = number(obj.get("length_px"), minimum=0)
            if "orientation_deg" not in obj:
                raise ValueError("线段缺少方向字段")
            angle = obj["orientation_deg"]
            if angle is None:
                if length != 0:
                    raise ValueError("非零长度线段缺少方向")
            else:
                number(angle, minimum=0)
                if angle >= 180 or length == 0:
                    raise ValueError("线段方向不符合 0–180° 约定")
            data = [
                *pair(obj.get("start_xy")),
                *pair(obj.get("end_xy")),
                length,
                angle,
                *pair(obj.get("drawn_start_xy"), integer=True),
                *pair(obj.get("drawn_end_xy"), integer=True),
            ]
            values.append((*("",) * len(CIRCLE_FIELDS), *data))
    return common, values


def extended_geometry_objects(op, report):
    """Ellipse rows are successful fits; polar rows are all examined peaks."""
    ellipse = op == "ellipse_fit"
    width, height = pair(report.get("input_wh"), integer=True, minimum=1)

    def count(key, maximum=None, minimum=0):
        return number(report.get(key), integer=True, minimum=minimum, maximum=maximum)

    examined = count("examined_count")
    drawn = count("drawn_count")
    limit = count("detail_limit", maximum=60 if ellipse else 300, minimum=1)
    common = {
        "input_width_px": width,
        "input_height_px": height,
        "examined_count": examined,
        "drawn_count": drawn,
        "detail_limit": limit,
    }
    if ellipse:
        contour_count = count("contour_count")
        eligible = count("eligible_count")
        rejected = count("rejected_fit_count")
        if not (eligible <= contour_count and examined == drawn + rejected):
            raise ValueError("椭圆拟合计数不一致")
        common.update(
            contour_count=contour_count,
            eligible_count=eligible,
            rejected_fit_count=rejected,
        )
        candidates = eligible
    else:
        candidates = count("detected_count")
        common["detected_count"] = candidates
    truncated = report.get("truncated")
    records = report.get("ellipses" if ellipse else "polar_lines")
    if (
        type(truncated) is not bool
        or truncated != (candidates > limit)
        or examined != min(candidates, limit)
        or drawn > examined
        or not isinstance(records, list)
        or len(records) != (drawn if ellipse else examined)
    ):
        raise ValueError("几何记录数、检查数或绘制上限不一致")
    common["truncated"] = int(truncated)
    objects = []
    for obj in records:
        if not isinstance(obj, dict):
            raise ValueError("几何记录必须是对象")
        if ellipse:
            objects.append(ellipse_object(obj, width, height))
        else:
            objects.append(polar_object(obj, width, height))
    if not ellipse and sum(obj["drawn"] for obj in objects) != drawn:
        raise ValueError("极坐标峰值的绘制计数不一致")
    return common, objects


def ellipse_object(obj, width, height):
    x, y = pair(obj.get("center_xy"))
    w, h = pair(obj.get("drawn_size_wh"))
    major = number(obj.get("major_diameter_px"))
    minor = number(obj.get("minor_diameter_px"))
    angle = number(obj.get("drawn_angle_deg"))
    ratio = number(obj.get("minor_major_ratio"))
    orientation = obj.get("major_orientation_deg")
    if (
        min(w, h) <= 0
        or max(w, h) >= 4 * max(width, height)
        or max(abs(x), abs(y)) >= 32768
        or major != max(w, h)
        or minor != min(w, h)
        or not math.isclose(ratio, minor / major)
        or "major_orientation_deg" not in obj
    ):
        raise ValueError("椭圆的原生绘制参数或长短轴不一致")
    if major == minor:
        if orientation is not None:
            raise ValueError("等轴椭圆方向应为 null")
    else:
        number(orientation, minimum=0)
        if orientation >= 180 or not math.isclose(
            orientation,
            (angle + (90 if h > w else 0)) % 180,
            abs_tol=1e-9,
        ):
            raise ValueError("椭圆长轴方向与绘制角不一致")
    return {
        "contour_points": number(obj.get("contour_points"), integer=True, minimum=5),
        "contour_area_px2": number(obj.get("contour_area_px2"), minimum=1),
        "center_x_px": x,
        "center_y_px": y,
        "major_diameter_px": major,
        "minor_diameter_px": minor,
        "major_orientation_clockwise_from_x_mod180_deg": orientation,
        "minor_major_ratio": ratio,
        "drawn_width_px": w,
        "drawn_height_px": h,
        "drawn_angle_deg": angle,
    }


def polar_object(obj, width, height):
    rho = number(obj.get("rho_px"))
    rad = number(obj.get("normal_angle_rad"), minimum=0)
    deg = number(obj.get("normal_angle_deg"), minimum=0)
    if (
        rad >= math.pi
        or deg >= 180
        or not math.isclose(deg, math.degrees(rad), abs_tol=1e-9)
    ):
        raise ValueError("极坐标法线角不一致")
    if "drawn_start_xy" not in obj or "drawn_end_xy" not in obj:
        raise ValueError("极坐标峰值缺少绘制端点字段")
    start, end = obj["drawn_start_xy"], obj["drawn_end_xy"]
    result = {
        "rho_px": rho,
        "normal_angle_rad": rad,
        "normal_angle_deg": deg,
        "drawn": 0,
    }
    if start is None and end is None:
        return result
    x, y = pair(start, integer=True, minimum=0)
    u, v = pair(end, integer=True, minimum=0)
    if not (x < width and u < width and y < height and v < height):
        raise ValueError("极坐标绘制端点超出输入尺寸")
    result.update(
        drawn=1,
        drawn_start_x_px=x,
        drawn_start_y_px=y,
        drawn_end_x_px=u,
        drawn_end_y_px=v,
    )
    return result


def chessboard_objects(report):
    """Validate complete grid or legitimate no-hit result before emitting rows."""
    width, height = pair(report.get("input_wh"), integer=True, minimum=1)
    if max(width, height) > 4096 or width * height > 1_000_000:
        raise ValueError("棋盘格输入尺寸超出安全范围")
    cols, rows = pair(report.get("pattern_inner_cols_rows"), integer=True, minimum=3)
    if max(cols, rows) > 15:
        raise ValueError("棋盘格内角点规格超出范围")
    expected = number(report.get("expected_corners"), integer=True, minimum=1)
    detected = number(report.get("detected_corners"), integer=True, minimum=0)
    records = report.get("corners_xy")
    found = report.get("found")
    status = report.get("status")
    refinement = report.get("refinement")
    if (
        expected != cols * rows
        or type(found) is not bool
        or not isinstance(records, list)
        or detected != len(records)
    ):
        raise ValueError("棋盘格规格或角点数量不一致")
    if found:
        if (
            detected != expected
            or status != "ok"
            or refinement
            not in ("native", "subpixel", "skipped_boundary", "skipped_invalid")
        ):
            raise ValueError("棋盘格完整检测状态或细化状态不一致")
    elif (
        detected != 0
        or status not in ("not_found", "image_too_small", "invalid_detection")
        or refinement != "not_available"
    ):
        raise ValueError("棋盘格未检出状态不一致")
    common = dict(
        input_width_px=width,
        input_height_px=height,
        pattern_inner_cols=cols,
        pattern_inner_rows=rows,
        expected_corners=expected,
        detected_corners=detected,
        chessboard_status=status,
        refinement=refinement,
    )
    objects = []
    for index, point in enumerate(records):
        x, y = pair(point, minimum=0)
        if x > width - 1 or y > height - 1:
            raise ValueError("棋盘格角点坐标超出本步输入图")
        objects.append(
            dict(
                point_index=index + 1,
                detection_row_index=index // cols + 1,
                detection_col_index=index % cols + 1,
                x_px=x,
                y_px=y,
            )
        )
    return common, objects


def geometry_rows(row, root):
    # Reports are bounded by load_report, plus each step's cap. Validate the
    # entire step before emitting any object rows; preserve report order.
    report, state, reason = report_for_row(row, root)

    def record(step="", op="", index="", state="", reason="", common=None, data=None):
        fields = {
            "input": row["input"],
            "batch_status": row["status"],
            "step": step,
            "op": op,
            "object_index": index,
            "state": state,
            "reason": reason,
            **(common or {}),
            **(data or {}),
        }
        return tuple(fields.get(k, "") for k in GEOMETRY_HEADER)

    if report is None:
        yield record(state=state, reason=reason)
        return
    emitted = False
    for step, detail in report.items():
        op = detail.get("op")
        if op not in (
            "circles",
            "lines",
            "lsd",
            "ellipse_fit",
            "polar_lines",
            "chessboard_corners",
        ):
            continue
        emitted = True
        try:
            if op == "chessboard_corners":
                common, objects = chessboard_objects(detail)
            elif op in ("ellipse_fit", "polar_lines"):
                common, objects = extended_geometry_objects(op, detail)
            else:
                counts, values = geometry_objects(op, detail)
                common = dict(zip(GEOMETRY_COMMON, counts, strict=True))
                objects = [
                    dict(zip((*CIRCLE_FIELDS, *LINE_FIELDS), v, strict=True))
                    for v in values
                ]
        except ValueError as exc:
            yield record(step, op, state="report_invalid", reason=str(exc))
            continue
        if not objects:
            rejected = common.get("rejected_fit_count", 0)
            yield record(
                step,
                op,
                state="all_rejected" if rejected else "no_objects",
                reason="全部已检查的椭圆拟合被拒绝" if rejected else "本步骤无对象记录",
                common=common,
            )
        for i, data in enumerate(objects, 1):
            reason = (
                "峰值直线未与图像相交"
                if op == "polar_lines" and data["drawn"] == 0
                else ""
            )
            yield record(step, op, i, "object", reason, common, data)
    if not emitted:
        yield record(state="no_geometry", reason="报告没有支持的几何测量步骤")


def scalar_rows(row, root, selectors):
    for step, field, state, val, reason in measurements(row, root, selectors):
        yield (row["input"], row["status"], step, field, state, val, reason)


def summarize(manifest, output, selectors=(), *, geometry=False):
    if geometry and selectors:
        raise ValueError("--geometry 与 --metric 不可同时使用")
    if output.suffix.lower() != ".csv":
        raise ValueError("请选择 .csv 输出文件，以免占用批处理结果路径")
    if link(manifest) or not manifest.is_file():
        raise ValueError("清单必须是普通文件，不能是链接")
    root = manifest.parent.resolve()
    errors = 0
    with manifest.open("r", encoding="utf-8-sig") as src:
        with output.open(
            "x", encoding="utf-8-sig", errors="backslashreplace", newline=""
        ) as dst:
            identity = os.fstat(dst.fileno())
            try:
                writer = csv.writer(dst)
                writer.writerow(GEOMETRY_HEADER if geometry else HEADER)
                for n, line in enumerate(src, 1):
                    try:
                        row = json.loads(line, object_pairs_hook=unique_object)
                        if not (
                            isinstance(row, dict)
                            and isinstance(row.get("input"), str)
                            and row.get("status") in ("ok", "error", "skipped")
                            and isinstance(row.get("reason", ""), str)
                        ):
                            raise ValueError("无效 input/status/reason")
                    except (ValueError, RecursionError) as exc:
                        raise ValueError(f"清单第 {n} 行：{exc}") from exc
                    records = (
                        geometry_rows(row, root)
                        if geometry
                        else scalar_rows(row, root, selectors)
                    )
                    for record in records:
                        state = record[5 if geometry else 4]
                        errors += row["status"] == "error" or state in (
                            "report_invalid",
                            "report_missing",
                        )
                        writer.writerow(map(cell, record))
                dst.flush()
            except BaseException:
                dst.close()
                if output.exists() and os.path.samestat(identity, output.lstat()):
                    output.unlink()
                raise
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="选择一次运行的 manifest*.jsonl")
    parser.add_argument("csv", type=Path, help="要创建的 CSV 文件（必须不存在）")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--metric",
        type=metric_selector,
        action="append",
        default=[],
        help="仅输出指定步骤及字段；可多次指定，例如 --metric 2:iou",
    )
    mode.add_argument(
        "--geometry",
        action="store_true",
        help="汇总霍夫圆、霍夫线段、LSD、椭圆拟合、标准霍夫直线峰值及棋盘格内角点",
    )
    args = parser.parse_args()
    try:
        return summarize(
            args.manifest,
            args.csv,
            tuple(dict.fromkeys(args.metric)),
            geometry=args.geometry,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
