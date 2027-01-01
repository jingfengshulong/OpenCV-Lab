"""Bounded grayscale H-dome / H-basin residual via geodesic reconstruction."""

import cv2
import numpy as np

from runtime import bounds, gray
from standard_ops import GRAY, MORPH, choice, num, op


@op(
    MORPH,
    "形态学 H-dome / H-basin",
    "dilate",
    "imgproc__filter",
    "灰度减去高度 h（饱和减法）作种子，经测地膨胀重建后以原灰度减重建得到亮峰残差；暗谷先反相再同法处理。输出实际 0–h 灰度级，不拉伸。限 100 万像素、1 亿像素次。平坦的全图也可能整图为 h，不是唯一峰或物体检测。",
    GRAY,
    choice(
        "mode",
        "特征",
        "亮峰 H-dome",
        ["亮峰 H-dome", "暗谷 H-basin"],
        "暗谷计算反相灰度的 H-dome，输出非负残差；不是恢复原图。",
    ),
    num("height", "截取高度 h", 64, 1, 255, "灰度级，不是空间核尺寸；残差上界为 h。"),
    choice(
        "connect",
        "测地邻域",
        "8 邻域",
        ["4 邻域", "8 邻域"],
        "重建跨四邻点或八邻点；复制边界，不引入额外的外部灰度。",
    ),
    num(
        "limit",
        "最大迭代次数",
        256,
        1,
        512,
        "包括确认无变化的一次传播；超限时结果仅为残差上界，报告未确认收敛。",
    ),
)
def morph_prominence(a, mode, height, connect, limit):
    h, w = a.shape[:2]
    bounds(w, h)
    pixels = w * h
    if pixels > 1_000_000:
        raise ValueError("形态学峰谷重建最多 100 万像素，请先缩小图像")
    g = gray(a)
    mask = 255 - g if mode == "暗谷 H-basin" else g
    marker = cv2.subtract(mask, np.full_like(mask, height))
    neighbor = cv2.getStructuringElement(
        cv2.MORPH_CROSS if connect == "4 邻域" else cv2.MORPH_RECT, (3, 3)
    )
    effective = min(limit, 100_000_000 // pixels)
    converged = False
    for performed in range(1, effective + 1):
        updated = cv2.min(
            cv2.dilate(marker, neighbor, borderType=cv2.BORDER_REPLICATE), mask
        )
        changed = cv2.countNonZero(cv2.compare(updated, marker, cv2.CMP_NE))
        marker = updated
        if changed == 0:
            converged = True
            break
    residual = cv2.subtract(mask, marker)
    reason = (
        "converged"
        if converged
        else "work_limit"
        if effective < limit
        else "iteration_limit"
    )
    return residual, dict(
        input_wh=[w, h],
        height_gray=height,
        performed_iterations=performed,
        effective_limit=effective,
        converged=converged,
        stop_reason=reason,
        last_changed_pixels=changed,
        nonzero_pixels=cv2.countNonZero(residual),
        full_height_pixels=int(np.count_nonzero(residual == height)),
        max_residual=int(residual.max()),
        mean_residual=float(residual.mean()),
    )
