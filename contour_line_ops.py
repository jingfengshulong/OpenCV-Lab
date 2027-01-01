"""Fit one infinite line to a bounded sample of the dominant silhouette's perimeter."""

import cv2
import numpy as np

from runtime import bgr, bounds, gray
from standard_ops import BGR, FEAT, choice, clip_polar_line, num, op


@op(
    FEAT,
    "轮廓直线拟合",
    "fitLine",
    "imgproc__shape",
    "先分割，再拟合最大 8 连通前景块的一条外轮廓。橙线是延伸到画布的拟合方向，不是实际线段；没有目标时不画线。输入最多 150 万像素。",
    BGR,
    num("level", "灰度阈值", 127, 0, 255, "亮前景取灰度 > 阈值，暗前景取 ≤ 阈值。"),
    choice(
        "polarity",
        "前景极性",
        "亮前景",
        ["亮前景", "暗前景"],
        "按前景像素数选最大块；并列取从上到下、从左到右最先遇到者。忽略孔洞边界。",
    ),
    choice(
        "loss",
        "距离损失",
        "Huber",
        ["L2", "L1", "Huber"],
        "L2 强调较远点；L1、Huber 降低离群点影响，但不会自动分出多条线。",
    ),
    num(
        "point_cap",
        "最多拟合点",
        512,
        8,
        2048,
        "超过上限时，沿外轮廓遍历顺序等间隔抽样；细至单像素的轮廓可能沿同一边往返。",
    ),
)
def contour_line(a, level, polarity, loss, point_cap):
    import math

    h, w = a.shape[:2]
    bounds(w, h)
    if w * h > 1_500_000:
        raise ValueError("轮廓直线拟合最多 150 万像素，请先缩小图像")
    mode = cv2.THRESH_BINARY if polarity == "亮前景" else cv2.THRESH_BINARY_INV
    mask = cv2.threshold(gray(a), level, 1, mode)[1]
    foreground = cv2.countNonZero(mask)
    out = bgr(a)
    report = dict(
        input_wh=[w, h],
        foreground_pixels=foreground,
        component_count=0,
        selected_pixels=0,
        contour_points=0,
        used_points=0,
        status="empty",
        point_xy=None,
        unit_direction_xy=None,
        angle_deg=None,
        mean_abs_distance_px=None,
        clipped_endpoints_xy=None,
    )
    if foreground == 0:
        return out, report
    if foreground == w * h:
        report.update(
            status="all_foreground", selected_pixels=foreground, component_count=1
        )
        return out, report
    # SAUF labels components in row-major order, so argmax has documented tie behavior.
    n, labels = cv2.connectedComponentsWithAlgorithm(mask, 8, cv2.CV_32S, cv2.CCL_SAUF)
    sizes = np.bincount(labels.ravel(), minlength=n)
    k = int(np.argmax(sizes[1:])) + 1
    contour = cv2.findContours(
        np.uint8(labels == k), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0][0]
    points = contour.reshape(-1, 2)
    count = len(points)
    used = min(count, point_cap)
    points = points[np.arange(used, dtype=np.int64) * count // used].astype(np.float32)
    report.update(
        component_count=n - 1,
        selected_pixels=int(sizes[k]),
        contour_points=count,
        used_points=used,
    )
    if used < 2 or np.all(points == points[0]):
        report["status"] = "insufficient_points"
        return out, report
    dist = {"L2": cv2.DIST_L2, "L1": cv2.DIST_L1, "Huber": cv2.DIST_HUBER}[loss]
    vx, vy, x, y = map(float, cv2.fitLine(points, dist, 0, 0.01, 0.01).ravel())
    norm = math.hypot(vx, vy)
    if not all(map(math.isfinite, (norm, x, y))) or norm < 1e-10:
        report["status"] = "invalid_fit"
        return out, report
    # OpenCV returns float32: snap cardinal directions within roundoff before clipping.
    vx = 0.0 if abs(vx) < 1e-7 else vx
    vy = 0.0 if abs(vy) < 1e-7 else vy
    norm = math.hypot(vx, vy)
    vx, vy = vx / norm, vy / norm
    if vy < 0 or (vy == 0 and vx < 0):
        vx, vy = -vx, -vy
    angle = math.degrees(math.atan2(vy, vx))
    distances = np.abs(
        (points[:, 0].astype(np.float64) - x) * vy
        - (points[:, 1].astype(np.float64) - y) * vx
    )
    ends = clip_polar_line(x * vy - y * vx, math.atan2(-vx, vy), w, h)
    if ends is not None:
        cv2.line(out, tuple(ends[0]), tuple(ends[1]), (15, 110, 255), 2, cv2.LINE_AA)
    report.update(
        status="ok",
        point_xy=[x, y],
        unit_direction_xy=[vx, vy],
        angle_deg=angle,
        mean_abs_distance_px=float(np.mean(distances)),
        clipped_endpoints_xy=ends,
    )
    return out, report
