"""Native detail enhancement, measured relative to the actual BGR input."""

import cv2
import numpy as np

from runtime import bgr, bounds, gray
from standard_ops import BGR, FILTER, num, op


@op(
    FILTER,
    "保边细节增强",
    "detailEnhance",
    "photo__render",
    "调用 OpenCV 原生细节增强，让局部纹理和明暗转折更明显，不是简单高斯反锐化，也不是去噪或真实细节恢复。灰度扩展为 BGR，尺寸不变。限短边至少 3 px、100 万像素。",
    BGR,
    num("sigma", "空间范围", 10, 1, 160, "sigma_s：原生滤波使用的空间尺度。"),
    num(
        "range_sigma",
        "颜色范围",
        0.15,
        0.05,
        1,
        "sigma_r：原生滤波的颜色范围，不是增强增益或亮度百分比。",
        0.05,
    ),
)
def detail_enhance(a, sigma, range_sigma):
    h, w = a.shape[:2]
    bounds(w, h)
    if h * w > 1_000_000 or min(h, w) < 3:
        raise ValueError("细节增强短边至少 3 px，最多 100 万像素")
    src = bgr(a)
    out = cv2.detailEnhance(src, sigma_s=sigma, sigma_r=range_sigma)
    delta = cv2.absdiff(out, src)
    return out, dict(
        input_wh=[w, h],
        input_channels=1 if a.ndim == 2 else 3,
        output_channels=3,
        changed_pixels=int(np.count_nonzero(np.any(delta != 0, axis=2))),
        mean_abs_channel_delta=float(delta.mean()),
        max_abs_channel_delta=int(delta.max()),
        gray_std_before=float(gray(src).std()),
        gray_std_after=float(gray(out).std()),
    )
