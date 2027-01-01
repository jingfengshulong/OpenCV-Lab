"""Fit intrinsics using already-exported complete chessboard reports."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from summarize_batch import chessboard_objects, report_for_row

MIN_VIEWS, MAX_VIEWS, MAX_MANIFEST = 5, 60, 250


def grid(cols, rows):
    """Object coordinates in square units, first detected corner as origin."""
    obj = np.zeros((rows * cols, 3), np.float32)
    obj[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2)
    return obj


def pose_constraints(obj, points, size):
    """Zhang homography equations in normalized image coordinates (preflight)."""
    w, h = size
    normalized = (points.astype(np.float64) - [(w - 1) / 2, (h - 1) / 2]) / max(size)
    spread = np.linalg.svd(normalized - normalized.mean(axis=0), compute_uv=False)
    if spread[0] < 1e-3 or spread[1] / spread[0] < 0.02:
        raise ValueError("角点过于集中或近共线")
    plane = obj[:, :2].astype(np.float64)
    plane -= plane.mean(axis=0)
    plane /= max(float(np.ptp(plane, axis=0).max()), 1)
    homography, _ = cv2.findHomography(plane, normalized, 0)
    if (
        homography is None
        or not np.isfinite(homography).all()
        or abs(np.linalg.det(homography)) < 1e-12
    ):
        raise ValueError("单应矩阵无效或近退化")

    def v(i, j):
        a, b, c = homography[:, i]
        d, e, f = homography[:, j]
        return np.array(
            [a * d, a * e + b * d, b * e, c * d + a * f, c * e + b * f, c * f]
        )

    constraints = np.stack((v(0, 1), v(0, 0) - v(1, 1)))
    norms = np.linalg.norm(constraints, axis=1)
    if np.any(norms <= 1e-12) or not np.isfinite(norms).all():
        raise ValueError("单应约束近退化")
    return constraints / norms[:, None]


def gather(manifest, step):
    root = manifest.resolve(strict=True).parent
    accepted, skipped, constraints = [], [], []
    signatures = set()
    dimensions = pattern = obj = None
    with manifest.open("r", encoding="utf-8-sig") as f:
        for i in range(MAX_MANIFEST + 1):
            line = f.readline(65537)
            if not line:
                break
            if i == MAX_MANIFEST or len(line) > 65536:
                raise ValueError("清单超过 250 行或单行超过 64 KiB，请先分组")
            row = json.loads(line)
            if not (
                isinstance(row, dict)
                and isinstance(row.get("input"), str)
                and row.get("status") in ("ok", "error", "skipped")
                and isinstance(row.get("reason", ""), str)
            ):
                raise ValueError(f"清单第 {i + 1} 行无效")
            name = row["input"]

            def skip(reason, detail=""):
                skipped.append(dict(input=name, reason=reason, detail=detail))

            if len(accepted) == MAX_VIEWS:
                skip("view_limit")
                continue
            report, state, detail = report_for_row(row, root)
            if report is None:
                skip(state, detail)
                continue
            r = report.get(str(step))
            if not r or r.get("op") != "chessboard_corners":
                skip("step_not_chessboard")
                continue
            try:
                common, points = chessboard_objects(r)
            except ValueError as exc:
                skip("report_invalid", str(exc))
                continue
            if not points:
                skip("no_complete_pattern", common["chessboard_status"])
                continue
            size, shape = tuple(r["input_wh"]), tuple(r["pattern_inner_cols_rows"])
            if dimensions is not None and (size != dimensions or shape != pattern):
                skip("incompatible_size_or_pattern")
                continue
            image = np.float32(r["corners_xy"])
            signature = image.tobytes()
            if signature in signatures:
                skip("duplicate_coordinates")
                continue
            board = grid(*shape)
            try:
                c = pose_constraints(board, image, size)
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                skip("degenerate_view", str(exc))
                continue
            dimensions, pattern, obj = size, shape, board
            constraints.append(c)
            accepted.append((name, image))
            signatures.add(signature)
    if len(accepted) < MIN_VIEWS:
        reasons = ", ".join(
            f"{k}={v}" for k, v in Counter(r["reason"] for r in skipped).items()
        )
        raise ValueError(
            f"仅 {len(accepted)} 张可用不同视图（跳过 {len(skipped)} 张），至少需要 {MIN_VIEWS} 张同尺寸/同规格视图；{reasons}"
        )
    singular = np.linalg.svd(np.vstack(constraints), compute_uv=False)
    quality = float(singular[4] / singular[0])
    if not math.isfinite(quality) or quality < 1e-4:
        raise ValueError(
            "平面单应约束秩不足或近退化：需要更多不同方向、明显倾斜的棋盘视图"
        )
    return accepted, skipped, dimensions, pattern, obj, quality


def fit_report(manifest, step, square_size, unit):
    if type(step) is not int or not 1 <= step <= 16:
        raise ValueError("步骤号须为 1–16")
    if not math.isfinite(square_size) or not 1e-12 <= square_size <= 1e12:
        raise ValueError("方格边长须为有限数且在 1e-12–1e12 范围内")
    if unit not in ("mm", "cm", "m", "unit"):
        raise ValueError("单位须明确选择 mm、cm、m 或 unit（任意一致单位）")
    accepted, skipped, size, pattern, obj, quality = gather(manifest, step)
    rms, k, distortion, rotations, translations = cv2.calibrateCamera(
        [obj.copy() for _ in accepted],
        [image for _, image in accepted],
        size,
        None,
        None,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-9),
    )
    d = distortion.ravel()
    if (
        k.shape != (3, 3)
        or d.shape != (5,)
        or not np.isfinite(k).all()
        or not np.isfinite(d).all()
        or not math.isfinite(rms)
        or rms < 0
        or min(k[0, 0], k[1, 1]) <= 0
        or len(rotations) != len(accepted)
        or len(translations) != len(accepted)
    ):
        raise ValueError("标定未返回有限且有效的五系数相机模型")
    w, h = size
    if not (
        0 <= k[0, 2] <= w - 1
        and 0 <= k[1, 2] <= h - 1
        and 0.05 * max(size)
        <= min(k[0, 0], k[1, 1])
        <= max(k[0, 0], k[1, 1])
        <= 100 * max(size)
    ):
        raise ValueError("拟合主点或焦距超出本工具的保守范围；请补充不同倾斜视图")
    if rms > 5 or np.max(np.abs(d)) > 10:
        raise ValueError(
            "拟合内 RMS 或畸变系数超出本工具的保守范围；请检查原始角点及拍摄姿态"
        )
    records, total_sq, total_points = [], 0.0, 0
    for (name, image), rvec, tvec in zip(
        accepted, rotations, translations, strict=True
    ):
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            raise ValueError("标定位姿非有限")
        rotation, _ = cv2.Rodrigues(rvec)
        depth = (obj @ rotation.T + tvec.ravel())[:, 2]
        if not np.isfinite(depth).all() or np.any(depth <= 0):
            raise ValueError("拟合棋盘位姿不在相机前方")
        projected, _ = cv2.projectPoints(obj.astype(np.float64), rvec, tvec, k, d)
        error = projected.reshape(-1, 2) - image
        sq = float(np.sum(error**2))
        scaled_t = tvec.ravel().astype(np.float64) * square_size
        if (
            not math.isfinite(sq)
            or not np.isfinite(rvec).all()
            or not np.isfinite(scaled_t).all()
        ):
            raise ValueError("标定位姿或重投影误差非有限")
        total_sq += sq
        total_points += len(image)
        records.append(
            dict(
                input=name,
                points=len(image),
                rms_px=math.sqrt(sq / len(image)),
                rvec=rvec.ravel().tolist(),
                tvec=scaled_t.tolist(),
            )
        )
    return dict(
        version=1,
        step=step,
        input_wh=list(size),
        pattern_inner_cols_rows=list(pattern),
        square_size=square_size,
        square_unit=unit,
        camera_matrix=k.tolist(),
        distortion_k1_k2_p1_p2_k3=d.tolist(),
        rms_px=float(rms),
        recomputed_rms_px=math.sqrt(total_sq / total_points),
        homography_constraint_sigma5_over_sigma1=quality,
        views=records,
        skipped=skipped,
        warning="拟合内误差不是独立验证精度；请使用不同姿态、覆盖画面边缘的独立视图验证。平面约束筛查不能保证标定条件良好。",
    )


def write_new_json(output, data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with output.open("x", encoding="utf-8", newline="\n") as f:
        identity = os.fstat(f.fileno())
        try:
            f.write(payload)
            f.flush()
        except BaseException:
            f.close()
            if output.exists() and os.path.samestat(identity, output.lstat()):
                output.unlink()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="新 JSON 文件（不得已存在）")
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--square-size", type=float, required=True)
    parser.add_argument("--unit", choices=("mm", "cm", "m", "unit"), required=True)
    args = parser.parse_args(argv)
    try:
        if os.path.lexists(args.output):
            raise FileExistsError("输出 JSON 已存在")
        report = fit_report(args.manifest, args.step, args.square_size, args.unit)
        write_new_json(args.output, report)
    except (ValueError, OSError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
        print(f"标定未完成：{exc}")
        return 1
    print(
        f"拟合 {len(report['views'])} 张视图，跳过 {len(report['skipped'])} 张；拟合内 RMS {report['rms_px']:.4f} px"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
