"""Reproducible synthetic disturbances. Do not change NumPy or OpenCV global RNG state."""

import cv2
import numpy as np

from runtime import bounds
from standard_ops import FILTER, SAME, choice, num, op


@op(
    FILTER,
    "固定种子加噪",
    "add",
    "core__array",
    "模拟扰动以比较预处理。高斯模式用 NumPy PCG64 逐通道采样，cv2.add 饱和相加；椒盐模式在不重复的位置把所有通道一起置黑或白。",
    SAME,
    choice(
        "mode", "噪声类型", "高斯", ["高斯", "椒盐"], "高斯改变强度；椒盐替换像素。"
    ),
    num("sigma", "高斯标准差", 18, 0, 100, "仅高斯使用。以 8 位灰阶为单位；0 不改图。"),
    num(
        "percent",
        "椒盐比例 (%)",
        5,
        0,
        100,
        "仅椒盐使用。不放回选取该比例的像素；0 不改图。",
    ),
    num(
        "seed",
        "随机种子",
        42,
        0,
        65535,
        "同尺寸、同通道、同版本下固定噪声样本；换种子可换一组扰动。",
    ),
)
def seeded_noise(a, mode, sigma, percent, seed):
    h, w = a.shape[:2]
    bounds(w, h)
    rng = np.random.Generator(np.random.PCG64(seed))
    if mode == "高斯":
        if sigma == 0:
            return a.copy()
        out = np.empty_like(a, order="C")
        # Keep float32 sampling scratch bounded, including on a full-size BGR input.
        for y in range(0, h, 128):
            rows = a[y : y + 128]
            noise = rng.standard_normal(rows.shape, dtype=np.float32)
            noise *= sigma
            out[y : y + 128] = cv2.add(rows, noise, dtype=cv2.CV_8U)
        return out

    out = a.copy(order="C")
    count = (h * w * percent + 50) // 100  # nearest integer, halves up
    if count:
        indices = rng.choice(h * w, size=count, replace=False)
        flat = out.reshape(h * w, -1)
        middle = (count + 1) // 2
        flat[indices[:middle]] = 255
        flat[indices[middle:]] = 0
    return out
