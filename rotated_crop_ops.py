"""根据可分离前景自动确定局部坐标，在原图上采样。"""

import cv2
import numpy as np

from runtime import bounds, gray
from standard_ops import GEO, SAME, choice, num, op


@op(
    GEO,
    "前景旋转框 · 拉正裁切",
    "minAreaRect",
    "imgproc__shape",
    "对阈值前景拟合最小面积矩形，把原图（非掩码）的长边转为水平并紧裁。不是物体检测或透视矫正。",
    SAME,
    num(
        "level",
        "灰度阈值",
        127,
        0,
        255,
        "亮前景 > 阈值；暗前景 ≤ 阈值。杂乱背景需先分割。",
    ),
    choice(
        "polarity",
        "前景极性",
        "亮前景",
        ["亮前景", "暗前景"],
        "按灰度建掩码，输出仍保留输入通道。",
    ),
    choice(
        "scope",
        "拟合范围",
        "最大连通块",
        ["最大连通块", "全部前景"],
        "按 8 连通像素数取最大；并列取最先扫描到的块。",
    ),
    choice(
        "interpolation",
        "插值",
        "线性",
        ["最近邻", "线性"],
        "原图外补零；标签图选最近邻。",
    ),
)
def rotated_crop(a, level, polarity, scope, interpolation):
    ih, iw = a.shape[:2]
    bounds(iw, ih)
    _, mask = cv2.threshold(
        gray(a),
        level,
        1,
        cv2.THRESH_BINARY if polarity == "亮前景" else cv2.THRESH_BINARY_INV,
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        mask, 8, cv2.CV_32S, cv2.CCL_SAUF
    )
    if count == 1:
        raise ValueError("没有前景，请调整阈值或切换极性。")
    if scope == "最大连通块":
        label = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        mask = labels == label
        used = int(stats[label, cv2.CC_STAT_AREA])
    else:
        used = int(mask.sum())

    # Each row's other foreground pixels lie between these two extrema; the hull is unchanged.
    ys = np.flatnonzero(mask.any(axis=1))
    left = np.argmax(mask, axis=1)[ys]
    right = iw - 1 - np.argmax(mask[:, ::-1], axis=1)[ys]
    pts = np.vstack((np.column_stack((left, ys)), np.column_stack((right, ys)))).astype(
        np.float32
    )
    box = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.float64)
    edges = box[1:3] - box[:2]
    spans = np.linalg.norm(edges, axis=1)
    if min(spans) < 1 - 0.0001:
        raise ValueError("前景旋转框过窄：两条边的像素中心跨度须至少为 1 px。")
    axes = edges / spans[:, None]
    for axis in axes:
        if abs(axis[0]) < 1e-6:
            axis[:] = [0, 1]
        elif axis[0] < 0:
            axis *= -1
    if abs(spans[0] - spans[1]) <= 0.0001:
        # For a square choose the more horizontal edge, then the downward diagonal.
        index = max(range(2), key=lambda i: (round(abs(axes[i, 0]), 6), axes[i, 1]))
    else:
        index = int(np.argmax(spans))
    u = axes[index]
    v = np.array([-u[1], u[0]])
    center = box.mean(axis=0)
    long, short = spans[index], spans[1 - index]
    w, h = int(np.floor(long + 0.5)) + 1, int(np.floor(short + 0.5)) + 1
    bounds(w, h)
    origin = center - (u * long + v * short) / 2
    corners = np.stack(
        (origin, origin + u * long, origin + u * long + v * short, origin + v * short)
    )
    linear = np.stack((u * ((w - 1) / long), v * ((h - 1) / short)))
    matrix = np.column_stack((linear, -linear @ origin))
    method = cv2.INTER_NEAREST if interpolation == "最近邻" else cv2.INTER_LINEAR
    out = cv2.warpAffine(
        a, matrix, (w, h), flags=method, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    return out, {
        "input_wh": [iw, ih],
        "output_wh": [w, h],
        "components": count - 1,
        "selected_pixels": used,
        "span_px": [float(long), float(short)],
        "angle_deg_image_xy": float(np.degrees(np.arctan2(u[1], u[0]))),
        "source_corners_for_output_tl_tr_br_bl": corners.tolist(),
        "input_to_output_2x3": matrix.tolist(),
        "coordinate_system": "pixel_centers",
    }
