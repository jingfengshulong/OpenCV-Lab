"""Local linear smoothing with a scalar luminance guide, using core OpenCV only."""

import cv2
import numpy as np

from runtime import bounds, gray
from standard_ops import FILTER, SAME, choice, num, op


@op(
    FILTER,
    "灰度引导滤波",
    "boxFilter",
    "imgproc__filter",
    "从输入自身提取灰度引导图，分别平滑各通道；亮度边缘能保留，等亮度的色彩边缘可能被抹平。基于局部线性模型，不需要 contrib。",
    SAME,
    num(
        "radius",
        "窗口半径 (px)",
        6,
        0,
        32,
        "窗口边长 = 2 × 半径 + 1；半径 0 原样输出。",
    ),
    num(
        "epsilon",
        "正则项 ε",
        0.01,
        0.0001,
        1,
        "亮度和颜色先除以 255。ε 以归一化亮度的平方为单位；越大越平滑。",
        0.0001,
    ),
    choice(
        "border",
        "边界延拓",
        "镜像",
        ["镜像", "复制"],
        "镜像不重复边缘像素；复制重复最外层像素。",
    ),
)
def guided_smooth(a, radius, epsilon, border):
    h, w = a.shape[:2]
    bounds(w, h)
    side = 2 * radius + 1
    flag = cv2.BORDER_REFLECT_101 if border == "镜像" else cv2.BORDER_REPLICATE
    report = {
        "function": "cv2.boxFilter",
        "guide": "gray(input) / 255",
        "radius": radius,
        "window": [side, side],
        "epsilon_normalized": epsilon,
        "border_type": "BORDER_REFLECT_101" if border == "镜像" else "BORDER_REPLICATE",
    }
    if not radius:
        return a.copy(), report

    def mean(plane):
        return cv2.boxFilter(plane, -1, (side, side), normalize=True, borderType=flag)

    out = np.empty_like(a)
    # Two cascaded box means need a 2r halo. At actual image edges OpenCV
    # extends the coefficient images with the SAME border as the source.
    for start in range(0, h, 96):
        end = min(start + 96, h)
        base = max(0, start - 2 * radius)
        tile = a[base : min(h, end + 2 * radius)]
        valid = slice(start - base, end - base)
        guide = gray(tile).astype(np.float64) / 255
        mu = mean(guide)
        var = np.maximum(mean(guide * guide) - mu * mu, 0)
        denominator = var + epsilon
        for c in range(1 if a.ndim == 2 else 3):
            if a.ndim == 2:
                mu_p, cov = mu, var
            else:
                p = tile[:, :, c].astype(np.float64) / 255
                mu_p = mean(p)
                cov = mean(guide * p) - mu * mu_p
            slope = cov / denominator
            offset = mu_p - slope * mu
            result = mean(slope)[valid] * guide[valid] + mean(offset)[valid]
            dest = out if a.ndim == 2 else out[:, :, c]
            dest[start:end] = np.clip(np.rint(result * 255), 0, 255)
    return out, report
