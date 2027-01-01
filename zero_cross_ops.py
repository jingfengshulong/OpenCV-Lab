"""Gaussian-smoothed signed Laplacian and discrete zero-crossing localization."""

import cv2
import numpy as np

from runtime import bounds, gray
from standard_ops import EDGE, MASK, choice, num, op


@op(
    EDGE,
    "LoG 零交叉边缘",
    "Laplacian",
    "imgproc__filter",
    "先高斯平滑，再计算带符号的浮点拉普拉斯（离散 LoG 近似）。只标记足够强的正负响应交界，不是拉普拉斯绝对值阈值，也不是 Canny。最多 150 万像素。",
    MASK,
    num(
        "sigma",
        "高斯标准差 px",
        1.2,
        0.3,
        5,
        "增大可抑制细小噪声，但可能合并相近边缘。",
        0.1,
    ),
    num(
        "threshold",
        "异号响应差下限",
        12,
        0,
        1020,
        "同一方向相邻异号值之差的绝对值，单位为 ksize=1 拉普拉斯原始响应；0 仍要求严格异号。",
    ),
    choice(
        "neighbors",
        "交叉检测方向",
        "水平/垂直",
        ["水平/垂直", "含对角线"],
        "检查水平及垂直方向，也可加入两条对角线方向；不比较图像外部。",
    ),
)
def zero_crossing(a, sigma, threshold, neighbors):
    h, w = a.shape[:2]
    bounds(w, h)
    if w * h > 1_500_000:
        raise ValueError("LoG 零交叉最多 150 万像素，请先缩小图像")
    smooth = cv2.GaussianBlur(
        gray(a).astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101
    )
    lap = cv2.Laplacian(smooth, cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT_101)
    # Suppress near-zero FP32 cancellation noise. This is tiny relative to one gray level.
    lap[np.abs(lap) <= 1e-4] = 0
    edge = np.zeros((h, w), np.uint8)
    offsets = [(0, 1), (1, 0)]
    if neighbors == "含对角线":
        offsets.extend([(1, 1), (1, -1)])
    for dy, dx in offsets:
        sy, sx = max(0, -dy), max(0, -dx)
        ey, ex = h - max(0, dy), w - max(0, dx)
        if ey <= sy or ex <= sx:
            continue
        first = lap[sy:ey, sx:ex]
        second = lap[sy + dy : ey + dy, sx + dx : ex + dx]
        opposite = (((first > 0) & (second < 0)) | ((first < 0) & (second > 0))) & (
            np.abs(first - second) >= threshold
        )
        # Mark the nearer-to-zero endpoint, ties favor first in the chosen direction.
        near = np.abs(first) <= np.abs(second)
        edge[sy:ey, sx:ex][opposite & near] = 255
        edge[sy + dy : ey + dy, sx + dx : ex + dx][opposite & ~near] = 255
        # Also catch a single exactly-zero pixel between two strictly opposite signs.
        # Wider zero plateaus are not localized as crossings.
        sy, sx = abs(dy), abs(dx)
        ey, ex = h - sy, w - sx
        if ey <= sy or ex <= sx:
            continue
        center = lap[sy:ey, sx:ex]
        before = lap[sy - dy : ey - dy, sx - dx : ex - dx]
        after = lap[sy + dy : ey + dy, sx + dx : ex + dx]
        cross = (((before > 0) & (after < 0)) | ((before < 0) & (after > 0))) & (
            np.abs(before - after) >= threshold
        )
        edge[sy:ey, sx:ex][(center == 0) & cross] = 255
    return edge, {
        "input_wh": [w, h],
        "edge_pixels": cv2.countNonZero(edge),
        "positive_pixels": int(np.count_nonzero(lap > 0)),
        "negative_pixels": int(np.count_nonzero(lap < 0)),
        "max_abs_response": float(np.max(np.abs(lap))),
    }
