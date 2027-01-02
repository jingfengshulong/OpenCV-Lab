"""Offline one-query/many-reference baseline using validated single-step recipes."""

import argparse
import json
import math
import os
import stat
from pathlib import Path

import cv2

from batch import (
    EXTENSIONS,
    linked,
    paired_image,
    paired_image_with_bytes,
    paired_root,
    write_new_group,
)
from engine import run, validate_recipe
from ranking_sheet import DEFAULT_SHEET_TOP_K, MAX_SHEET_TOP_K, ContactSheet

MAX_CANDIDATES = 256
MAX_DIRECTORY_ENTRIES = 4096
MAX_RECIPE_BYTES = 65536
# The first field is the default. Never infer a direction from a report value.
METRICS = {
    "hog_compare": {"cosine_similarity": "max", "l2_distance": "min"},
    "lbp_compare": {
        "hellinger_distance": "min",
        "l1_distance": "min",
        "chi_square_symmetric": "min",
        "histogram_intersection": "max",
    },
    "contour_fourier_compare": {"l2_distance": "min", "cosine_similarity": "max"},
    "shape_compare": {"distance": "min"},
    "ssim_map": {"mean_ssim": "max"},
}
STATES = ("ranked", "undefined", "missing", "nonfinite", "invalid", "error")


def read_recipe(path, metric=None):
    path = paired_root(path.parent) / path.name
    if linked(path) or not path.is_file():
        raise ValueError("配方须为非链接的普通文件")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("配方须为普通文件")
        raw = stream.read(MAX_RECIPE_BYTES + 1)
    if len(raw) > MAX_RECIPE_BYTES:
        raise ValueError("配方最多 64 KiB")
    steps = validate_recipe(json.loads(raw))
    if len(steps) != 1 or not steps[0]["enabled"] or steps[0]["op"] not in METRICS:
        raise ValueError(
            "请导出仅含一个启用的 HOG、LBP、傅里叶轮廓、Hu 剪影或 SSIM 比较步骤的配方"
        )
    step = steps[0]
    options = METRICS[step["op"]]
    field = metric if metric is not None else next(iter(options))
    if field not in options:
        raise ValueError("该比较算子的可用排序字段：" + "、".join(options))
    return {"version": 1, "steps": [step]}, field, options[field]


def candidate_names(root):
    names = []
    with os.scandir(root) as entries:
        for i, entry in enumerate(entries, 1):
            if i > MAX_DIRECTORY_ENTRIES:
                raise ValueError("图库目录最多 4096 个直接条目，请选取更小的实验目录")
            if Path(entry.name).suffix.lower() in EXTENSIONS:
                names.append(entry.name)
                if len(names) > MAX_CANDIDATES:
                    raise ValueError("图库最多 256 张候选图，不自动截断")
    # Never descend into subfolders; duplicate content/hardlinks remain separate
    # named candidates. Image-suffix links/directories are explicit error rows.
    return sorted(names)


def score_report(report, field):
    if field not in report:
        return "missing", None
    score = report[field]
    if score is None:
        return "undefined", None
    if type(score) not in (int, float):
        return "invalid", None
    if not math.isfinite(score):
        return "nonfinite", None
    return "ranked", score


def json_report(report):
    # JSON cannot represent infinities or NaNs. Preserve finite values/shape;
    # explicitly record nonfinite metric status separately instead of faking 0.
    return json.loads(json.dumps(report, allow_nan=True), parse_constant=lambda _: None)


def rank_key(row, order):
    return (
        row["score"] if order == "min" else -row["score"],
        row["reference"],
    )


def rank_references(
    recipe_path,
    query_path,
    reference_dir,
    metric=None,
    *,
    sheet=None,
    exclude_query_copies=False,
):
    def read_input(root, relative):
        if exclude_query_copies:
            return paired_image_with_bytes(root, relative)
        image, identity = paired_image(root, relative)
        return image, identity, None

    recipe, field, order = read_recipe(recipe_path, metric)
    step = recipe["steps"][0]
    root = paired_root(reference_dir)
    if not root.is_dir():
        raise ValueError("图库须为已存在的普通目录")
    names = candidate_names(root)
    try:
        query, identity, query_bytes = read_input(
            paired_root(query_path.parent), Path(query_path.name)
        )
    except ValueError as exc:
        raise ValueError("查询图无效：" + str(exc)) from exc
    if sheet is not None:
        sheet.set_query(query)
    rows = []
    for name in names:
        row = {"reference": name, "rank": None, "score": None}
        try:
            ref, ref_identity, ref_bytes = read_input(root, Path(name))
            row["same_file_as_query"] = os.path.samestat(identity, ref_identity)
            row["reference_wh"] = [ref.shape[1], ref.shape[0]]
            if exclude_query_copies and (
                row["same_file_as_query"] or query_bytes == ref_bytes
            ):
                reason = (
                    "same_file_as_query"
                    if row["same_file_as_query"]
                    else "identical_query_bytes"
                )
                row.update(status="excluded", reason=reason)
                rows.append(row)
                continue
            report = {}
            run(query, step["op"], step["params"], ref, report=report)
            state, score = score_report(report, field)
            row.update(status=state, score=score, report=json_report(report))
        except (ValueError, cv2.error) as exc:
            # Expected per-pair failures (decode, size, segmentation, native API).
            row.update(
                status="error",
                reason=str(exc) if isinstance(exc, ValueError) else "OpenCV 比较失败",
            )
        if sheet is not None and row["status"] == "ranked":
            sheet.offer(name, rank_key(row, order), ref)
        rows.append(row)
    ranked = sorted(
        (row for row in rows if row["status"] == "ranked"),
        key=lambda row: rank_key(row, order),
    )
    for i, row in enumerate(ranked, 1):
        row["rank"] = i
    unranked = [row for row in rows if row["status"] != "ranked"]
    states = STATES + (("excluded",) if exclude_query_copies else ())
    counts = {state: sum(row["status"] == state for row in rows) for state in states}
    return {
        "version": 1,
        "query": query_path.name,
        "query_wh": [query.shape[1], query.shape[0]],
        "recipe": recipe,
        "metric": field,
        "order": order,
        **({"exclude_query_copies": True} if exclude_query_copies else {}),
        "counts": counts,
        "results": ranked + unranked,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="页面导出的单步比较配方 JSON")
    parser.add_argument("query", type=Path, help="查询图（不自动缩放）")
    parser.add_argument(
        "references", type=Path, help="参考图目录（不递归，最多 256 张）"
    )
    parser.add_argument("output", type=Path, help="新 JSON 排名报告，不覆盖已有文件")
    parser.add_argument(
        "--metric", help="该比较算子的顶层距离/相似度字段；方向由字段确定"
    )
    parser.add_argument(
        "--sheet",
        type=Path,
        help="另存排名 PNG 缩略图（与 JSON 同目录且不在参考图库内）",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help=f"缩略图显示前 1–{MAX_SHEET_TOP_K} 名，默认 {DEFAULT_SHEET_TOP_K}；不截断 JSON",
    )
    parser.add_argument(
        "--exclude-query-copies",
        action="store_true",
        help="不评分查询文件及其逐字节相同的副本；仍列入 JSON",
    )
    args = parser.parse_args(argv)
    try:
        target = paired_root(args.output.parent)
        if not target.is_dir() or args.output.suffix.lower() != ".json":
            raise ValueError("输出须为已存在目录中的新 JSON 文件")
        dest = target / args.output.name
        if os.path.lexists(dest):
            raise ValueError("输出文件已存在，不覆盖")
        sheet = None
        paths = {"ranking": Path(dest.name)}
        if args.sheet is not None:
            sheet = ContactSheet(
                DEFAULT_SHEET_TOP_K if args.top_k is None else args.top_k
            )
            if (
                paired_root(args.sheet.parent) != target
                or args.sheet.suffix.lower() != ".png"
                or target.is_relative_to(paired_root(args.references))
            ):
                raise ValueError(
                    "缩略排名图须为与 JSON 同目录且不在参考图库内的新 PNG 文件"
                )
            sheet_path = target / args.sheet.name
            if os.path.lexists(sheet_path):
                raise ValueError("缩略排名图已存在，不覆盖")
            paths["sheet"] = Path(sheet_path.name)
        elif args.top_k is not None:
            raise ValueError("--top-k 需要 --sheet")
        result = rank_references(
            args.recipe,
            args.query,
            args.references,
            args.metric,
            sheet=sheet,
            exclude_query_copies=args.exclude_query_copies,
        )
        data = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        artifacts = {"ranking": (data + "\n").encode("utf-8", "backslashreplace")}
        if sheet is not None:
            artifacts["sheet"] = sheet.render(result)
        write_new_group(target, paths, artifacts)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))
    print(
        f"{result['metric']} ({result['order']}): "
        f"{result['counts']['ranked']}/{len(result['results'])} ranked -> {dest.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
