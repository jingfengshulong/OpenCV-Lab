"""Windowed grayscale SSIM on a fixed intensity scale (Gaussian population moments)."""

import cv2
import numpy as np

from pair_math import same_grid
from runtime import gray
from standard_ops import num, op


@op(
    "特征与轮廓",
    "双图结构相似度 SSIM",
    "GaussianBlur",
    "imgproc__filter",
    "在对齐的灰度图上比较局部亮度、对比度与结构。白=1、中灰=0、黑=−1；不代表物体身份或匹配概率。",
    "原尺寸灰度相似度图（仅末步）",
    num("window", "高斯窗口边长", 11, 3, 21, "奇数像素；大窗口汇总更大邻域。", 2),
    num("sigma", "高斯标准差", 1.5, 0.5, 5.0, "单位为像素；小值更重视中心。", 0.1),
    external=True,
    source="同尺寸、已对齐的灰度或 BGR 双图",
)
def ssim_map(a, window, sigma, *, template_image=None):
    ref = same_grid(a, template_image)
    left, right = gray(a), gray(ref)
    h, w = left.shape
    # Limit peak temporary storage: compute strips with the full kernel halo.
    rows = max(1, 65536 // w)
    radius = window // 2
    out = np.empty((h, w), np.uint8)
    total = 0.0
    c1, c2 = (255 * 0.01) ** 2, (255 * 0.03) ** 2

    for start in range(0, h, rows):
        stop = min(start + rows, h)
        lo, hi = max(0, start - radius), min(h, stop + radius)
        interior = slice(start - lo, stop - lo)
        x, y = left[lo:hi].astype(np.float64), right[lo:hi].astype(np.float64)

        def avg(v):
            return cv2.GaussianBlur(
                v, (window, window), sigma, borderType=cv2.BORDER_REFLECT_101
            )[interior]

        mx, my = avg(x), avg(y)
        vx = np.maximum(0, avg(x * x) - mx * mx)
        vy = np.maximum(0, avg(y * y) - my * my)
        # Bound floating-point residuals for flat patches by Cauchy–Schwarz.
        bound = np.sqrt(vx * vy)
        cov = np.clip(avg(x * y) - mx * my, -bound, bound)
        s = (2 * mx * my + c1) / (mx * mx + my * my + c1)
        s *= (2 * cov + c2) / (vx + vy + c2)
        np.clip(s, -1, 1, out=s)
        total += float(s.sum())
        out[start:stop] = np.rint((s + 1) * 127.5).astype(np.uint8)

    return out, dict(
        mean_ssim=total / (h * w),
        pixels=h * w,
        data_range=255,
        border_type="BORDER_REFLECT_101",
    )
