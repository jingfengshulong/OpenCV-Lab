"""Inspect whether a complete checkerboard calibration pattern is detected."""

import cv2
import numpy as np

from runtime import bgr, bounds, gray
from standard_ops import BGR, FEAT, choice, num, op


@op(
    FEAT,
    "棋盘格内角点检测",
    "findChessboardCorners",
    "calib3d",
    "在灰度图检测完整棋盘格，按 OpenCV 返回顺序画连线及内角点。可额外进行亚像素细化；不估计内参、姿态或标定误差。最多 100 万像素。",
    BGR,
    num(
        "cols",
        "内角点列数",
        9,
        3,
        15,
        "棋盘格横向方格数减 1，并非横向方格数。旋转图也使用棋盘格实际行列规格。",
    ),
    num(
        "rows",
        "内角点行数",
        6,
        3,
        15,
        "棋盘格纵向方格数减 1；需要检出完整的指定尺寸，不显示部分结果。",
    ),
    choice(
        "refine",
        "位置细化",
        "亚像素",
        ["原生检测", "亚像素"],
        "亚像素模式对原生角点再使用 cornerSubPix，半窗口为 3×3（实际 7×7），30 次迭代或 0.01 px 停止；过靠边时跳过。",
    ),
)
def chessboard_corners(a, cols, rows, refine):
    h, w = a.shape[:2]
    bounds(w, h)
    if w * h > 1_000_000:
        raise ValueError("棋盘格检测最多 100 万像素，请先缩小图像")
    pattern = (cols, rows)
    expected = cols * rows
    out = bgr(a)
    report = {
        "input_wh": [w, h],
        "pattern_inner_cols_rows": [cols, rows],
        "expected_corners": expected,
        "detected_corners": 0,
        "found": False,
        "status": "not_found",
        "refinement": "not_available",
        "corners_xy": [],
    }
    if min(w, h) < 16:
        report["status"] = "image_too_small"
        return out, report
    g = gray(a)
    if int(g.min()) == int(g.max()):
        return out, report
    found, corners = cv2.findChessboardCorners(
        g,
        pattern,
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK,
    )
    if not found:
        return out, report
    if corners is None or corners.shape != (expected, 1, 2):
        report["status"] = "invalid_detection"
        return out, report
    points = corners[:, 0, :]
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    if (
        not np.isfinite(points).all()
        or np.any(lo < 0)
        or hi[0] > w - 1
        or hi[1] > h - 1
    ):
        report["status"] = "invalid_detection"
        return out, report
    report["refinement"] = "native"
    if refine == "亚像素":
        if np.any(lo < 4) or hi[0] > w - 5 or hi[1] > h - 5:
            report["refinement"] = "skipped_boundary"
        else:
            candidate = cv2.cornerSubPix(
                g,
                corners.copy(),
                (3, 3),
                (-1, -1),
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
            )
            p = candidate[:, 0, :]
            if np.isfinite(p).all() and np.all(p >= 0) and np.all(p <= [w - 1, h - 1]):
                corners = candidate
                report["refinement"] = "subpixel"
            else:
                report["refinement"] = "skipped_invalid"
    cv2.drawChessboardCorners(out, pattern, corners, True)
    report.update(
        found=True,
        status="ok",
        detected_corners=expected,
        corners_xy=corners[:, 0, :].astype(np.float64).tolist(),
    )
    return out, report
