"""Grayscale opening and closing by bounded morphological reconstruction."""

import cv2
import numpy as np

from runtime import bounds, gray
from standard_ops import GRAY, MORPH, choice, kernel, num, op


@op(
    MORPH,
    "形态学开/闭重建",
    "erode",
    "imgproc__filter",
    "先用矩形腐蚀产生种子，再反复测地膨胀并限制在原灰度 mask 以下；闭重建用反相对偶。恢复仍含有效种子的连通结构，去除不含种子的亮/暗小结构。灰度输出。限 100 万像素、1 亿像素次。",
    GRAY,
    choice(
        "mode",
        "重建模式",
        "开重建",
        ["开重建", "闭重建"],
        "开重建去除未保留种子的亮结构，闭重建对暗结构作对偶处理。",
    ),
    kernel(9, 31),
    choice(
        "connect",
        "测地邻域",
        "8 邻域",
        ["4 邻域", "8 邻域"],
        "传播一步只跨相邻像素；初始种子始终使用所选大小矩形核，邻域选择与种子核独立。",
    ),
    num(
        "limit",
        "最大迭代次数",
        256,
        1,
        512,
        "包括用于确认收敛的最后一次传播；实际次数受总工作量上限约束，未确认相等时明确报告截断。",
    ),
)
def morph_reconstruct(a, mode, k, connect, limit):
    h, w = a.shape[:2]
    bounds(w, h)
    pixels = w * h
    if pixels > 1_000_000:
        raise ValueError("形态学重建最多 100 万像素，请先缩小图像")
    g = gray(a)
    mask = 255 - g if mode == "闭重建" else g
    marker = cv2.erode(mask, np.ones((k, k), np.uint8), borderType=cv2.BORDER_REPLICATE)
    neighbor = cv2.getStructuringElement(
        cv2.MORPH_CROSS if connect == "4 邻域" else cv2.MORPH_RECT, (3, 3)
    )
    effective = min(limit, 100_000_000 // pixels)
    converged = False
    performed = last_changed = 0
    for i in range(effective):
        updated = cv2.min(
            cv2.dilate(marker, neighbor, borderType=cv2.BORDER_REPLICATE), mask
        )
        last_changed = cv2.countNonZero(cv2.compare(updated, marker, cv2.CMP_NE))
        marker = updated
        performed = i + 1
        if last_changed == 0:
            converged = True
            break
    out = 255 - marker if mode == "闭重建" else marker
    reason = (
        "converged"
        if converged
        else "work_limit"
        if effective < limit
        else "iteration_limit"
    )
    return out, dict(
        input_wh=[w, h],
        performed_iterations=performed,
        effective_limit=effective,
        converged=converged,
        stop_reason=reason,
        last_changed_pixels=last_changed,
        changed_pixels=cv2.countNonZero(cv2.compare(out, g, cv2.CMP_NE)),
    )
