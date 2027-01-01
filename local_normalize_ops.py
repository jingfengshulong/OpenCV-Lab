"""Local contrast standardization using signed neighborhood residuals."""

import cv2
import numpy as np

from runtime import bounds, gray
from standard_ops import FILTER, GRAY, kernel, num, op


@op(
    FILTER,
    "局部对比度标准化",
    "boxFilter",
    "imgproc__filter",
    "先转灰度，再用局部均值 m、标准差 s 计算 z=(g−m)/max(s,下限)，显示为 128+增益×z。区别于均值除法校正或局部标准差图；保留相对亮暗而非原图绝对亮度。限 150 万像素。",
    GRAY,
    kernel(31, 101),
    num(
        "sigma_floor",
        "标准差下限",
        5,
        1,
        64,
        "标准差以灰度级为单位；小于下限的窗口使用下限，减少平坦区域噪声放大。",
    ),
    num(
        "gain",
        "每单位 z 的亮度增益",
        32,
        1,
        128,
        "z 无量纲；结果取整截断到 0–255，零响应为 128。",
    ),
)
def local_normalize(a, k, sigma_floor, gain):
    h, w = a.shape[:2]
    bounds(w, h)
    if w * h > 1_500_000:
        raise ValueError("局部对比度标准化最多 150 万像素，请先缩小图像")
    g = gray(a)
    # Population moments over the same reflected square neighborhood.
    mean = cv2.boxFilter(
        g, cv2.CV_64F, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT_101
    )
    sigma = cv2.sqrBoxFilter(
        g, cv2.CV_64F, (k, k), normalize=True, borderType=cv2.BORDER_REFLECT_101
    )
    sigma -= mean * mean
    # For integer gray levels, tiny positive values here are only FP round-off.
    sigma[sigma < 1e-8] = 0
    np.sqrt(sigma, out=sigma)
    floored = int(np.count_nonzero(sigma < sigma_floor))
    z = (g - mean) / np.maximum(sigma, sigma_floor)
    mapped = 128 + gain * z
    clipped = int(np.count_nonzero((mapped < 0) | (mapped > 255)))
    out = np.rint(np.clip(mapped, 0, 255)).astype(np.uint8)
    return out, dict(
        input_wh=[w, h],
        sigma_min=float(sigma.min()),
        sigma_max=float(sigma.max()),
        floored_pixels=floored,
        floored_fraction=floored / (w * h),
        clipped_pixels=clipped,
        clipped_fraction=clipped / (w * h),
    )
