"""Native HOG pixel votes displayed as unnormalized, nonoverlapping cell histograms."""

import cv2
import numpy as np

from runtime import bounds, gray
from standard_ops import FEAT, num, op


@op(
    FEAT,
    "HOG 梯度方向直方图",
    "HOGDescriptor",
    "objdetect",
    "灰度梯度使用原生 HOGDescriptor.computeGradient 的无符号方向插值投票；逐格累积并画方向线，按实际格面积平均后全图统一缩放。不是完整的分块归一化 HOG 描述子。保留原尺寸，右下不足整格只统计实际像素；最多 100 万像素。",
    "原尺寸灰度方向图（仅末步）",
    num("cell", "单元格边长 px", 16, 8, 32, "较小格展示更细的局部方向结构。", 8),
    num(
        "bins",
        "方向分箱数",
        9,
        4,
        12,
        "无符号梯度 0–180°（向右为 0°，向下为 90°），等宽分箱。",
    ),
)
def hog_cells(a, cell, bins):
    h, w = a.shape[:2]
    bounds(w, h)
    if h * w > 1_000_000:
        raise ValueError("HOG 方向图最多 100 万像素，请先缩小图像")

    # Only call the native gradient-voting stage. The dummy window/blocks specify
    # a valid descriptor configuration; they do not crop or resize the source.
    hog = cv2.HOGDescriptor(
        (cell, cell),
        (cell, cell),
        (cell, cell),
        (cell, cell),
        bins,
        1,
        -1.0,
        0,
        0.2,
        False,
        64,
        False,
    )
    votes, angles = hog.computeGradient(gray(a), None, None)
    ny, nx = (h + cell - 1) // cell, (w + cell - 1) // cell
    ids = (np.arange(h)[:, None] // cell) * nx + np.arange(w)[None, :] // cell
    counts = np.zeros(ny * nx * bins, np.float64)
    for i in range(2):
        ix = ids * bins + angles[:, :, i]
        counts += np.bincount(ix.ravel(), votes[:, :, i].ravel(), minlength=counts.size)
    hist = counts.reshape(ny, nx, bins)
    areas = (
        np.minimum(cell, h - cell * np.arange(ny))[:, None]
        * np.minimum(cell, w - cell * np.arange(nx))[None, :]
    )
    density = hist / areas[:, :, None]
    peak = float(density.max())
    theta = (np.arange(bins) + 0.5) * np.pi / bins
    out = np.zeros((h, w), np.uint8)
    if peak:
        # Plot each cell independently so short edge cells cannot overlap.
        for y, x in np.argwhere(np.any(hist > 0, axis=2)):
            patch = out[y * cell : (y + 1) * cell, x * cell : (x + 1) * cell]
            ph, pw = patch.shape
            cx, cy = (pw - 1) / 2, (ph - 1) / 2
            radius = min(cx, cy)
            for b in np.argsort(density[y, x]):
                value = density[y, x, b]
                if not value:
                    continue
                weight = float(np.sqrt(value / peak))
                dx = float(np.cos(theta[b])) * radius * weight
                dy = float(np.sin(theta[b])) * radius * weight
                cv2.line(
                    patch,
                    (round(cx - dx), round(cy - dy)),
                    (round(cx + dx), round(cy + dy)),
                    max(1, round(255 * weight)),
                )
    marginal = hist.sum(axis=(0, 1))
    total = float(marginal.sum())
    return out, {
        "input_wh": [w, h],
        "cell_grid_wh": [nx, ny],
        "padding_wh": [0, 0],
        "partial_cells": nx * ny - (w // cell) * (h // cell),
        "raw_histogram_length": int(hist.size),
        "active_cells": int(np.count_nonzero(hist.sum(axis=2))),
        "bin_centers_deg": ((np.arange(bins) + 0.5) * 180 / bins).tolist(),
        "orientation_votes": marginal.tolist(),
        "total_gradient_vote": total,
        "peak_cell_mean_vote": peak,
    }
