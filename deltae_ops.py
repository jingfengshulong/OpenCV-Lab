"""Pixel-aligned CIE76 distances using OpenCV's floating-point sRGB → Lab."""

import cv2
import numpy as np

from pair_math import same_grid
from standard_ops import COLOR, num, op


@op(
    COLOR,
    "双图 Lab 色差 ΔE76",
    "cvtColor",
    "imgproc__color__conversions",
    "比较相同位置在 CIELAB 中的欧氏距离。0 为无色差；预览越亮差异越大。不会对齐图像或校正光照。",
    "原尺寸灰度色差图（仅末步）",
    num(
        "display_max",
        "显示白点 ΔE",
        50,
        1,
        250,
        "色差达到此值显示为白，仅影响预览映射。",
    ),
    num(
        "threshold",
        "超限阈值 ΔE",
        10,
        0,
        250,
        "统计色差严格大于此值的像素，不改变预览。",
    ),
    external=True,
    source="假定为 sRGB 的同尺寸已对齐灰度或 BGR 双图",
)
def deltae76(a, display_max, threshold, *, template_image=None):
    ref = same_grid(a, template_image)
    h, w = a.shape[:2]
    distances = np.empty((h, w), np.float32)
    out = np.empty((h, w), np.uint8)
    rows = max(1, 65536 // w)
    exceed = 0

    def lab(strip):
        if strip.ndim == 2:
            strip = cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
        return cv2.cvtColor(strip.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)

    for start in range(0, h, rows):
        sl = slice(start, start + rows)
        diff = lab(a[sl]) - lab(ref[sl])
        d = distances[sl]
        np.sqrt(np.einsum("ijk,ijk->ij", diff, diff), out=d)
        exceed += int(np.count_nonzero(d > threshold))
        out[sl] = np.rint(np.minimum(d * (255.0 / display_max), 255)).astype(np.uint8)
    mean = float(distances.mean(dtype=np.float64))
    maximum = float(distances.max())
    # Distance buffer is no longer needed in spatial order: reuse for selection.
    p50, p95 = np.percentile(distances.reshape(-1), [50, 95], overwrite_input=True)
    return out, dict(
        mean_delta_e=mean,
        median_delta_e=float(p50),
        p95_delta_e=float(p95),
        max_delta_e=maximum,
        above_count=exceed,
        above_fraction=exceed / (w * h),
        pixels=w * h,
    )
