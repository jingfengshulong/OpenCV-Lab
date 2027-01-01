"""Discrete, centered point-spread kernels for reproducible blur experiments."""

import cv2
import numpy as np

from runtime import bounds
from standard_ops import FILTER, SAME, choice, num, op


def discrete_psf(mode, size, angle):
    r = size // 2
    mask = np.zeros((size, size), np.uint8)
    if mode == "运动线段":
        theta = np.deg2rad(angle)
        dx, dy = np.rint(r * np.array([np.cos(theta), np.sin(theta)])).astype(int)
        # Mirror a single half to keep the centroid centered even on raster ties.
        cv2.line(mask, (r, r), (r + int(dx), r + int(dy)), 1, lineType=cv2.LINE_8)
        mask = np.maximum(mask, mask[::-1, ::-1])
    else:
        cv2.circle(mask, (r, r), r, 1, thickness=-1, lineType=cv2.LINE_8)
    return mask


@op(
    FILTER,
    "运动与散焦模糊",
    "filter2D",
    "imgproc__filter",
    "用均匀线段近似相机运动，用均匀实心圆盘近似散焦。点光源会扩展为所选的离散点扩散函数（PSF）。",
    SAME,
    choice(
        "mode",
        "点扩散形状",
        "运动线段",
        ["运动线段", "散焦圆盘"],
        "均匀直线运动或圆盘平均，不是实际镜头标定。",
    ),
    num(
        "size",
        "核边长 (px)",
        11,
        1,
        31,
        "奇数。1 保留原图，圆盘半径为（边长−1）/2，线段端点取最近像素中心。",
        2,
    ),
    num(
        "angle",
        "线段角度 (°)",
        0,
        0,
        179,
        "图像坐标向右为 0°，向下为 90°；两端对称。圆盘忽略角度。",
    ),
)
def psf_blur(a, mode, size, angle):
    h, w = a.shape[:2]
    bounds(w, h)
    r = size // 2
    mask = discrete_psf(mode, size, angle)
    count = int(np.count_nonzero(mask))
    out = cv2.filter2D(
        a, -1, mask.astype(np.float32) / count, borderType=cv2.BORDER_REFLECT_101
    )
    return out, {
        "support_rows": ["".join(map(str, row)) for row in mask],
        "support_pixels": count,
        "weight": 1 / count,
        "anchor_xy": [r, r],
        "border_type": "BORDER_REFLECT_101",
    }


@op(
    FILTER,
    "已知核正则去模糊",
    "dft",
    "core__array",
    "按给定的运动线段或散焦圆盘作频域正则逆滤波。假设图像周期延拓，不估计真实模糊核，也不保证找回细节。",
    SAME,
    choice(
        "mode",
        "假定点扩散形状",
        "运动线段",
        ["运动线段", "散焦圆盘"],
        "应与退化的形状和方向匹配。",
    ),
    num(
        "size",
        "假定核边长 (px)",
        5,
        1,
        31,
        "奇数；1 表示无模糊，直接返回原图。不可大于图像短边。",
        2,
    ),
    num("angle", "线段角度 (°)", 0, 0, 179, "向右为 0°，向下为 90°；圆盘忽略该值。"),
    num(
        "k",
        "正则项 K",
        0.01,
        0.001,
        0.5,
        "分母 |H|² + K 中的正数。较大值抑制噪声放大，也会压低细节。直流保持。",
        0.001,
    ),
)
def psf_restore(a, mode, size, angle, k):
    h, w = a.shape[:2]
    bounds(w, h)
    if size > min(h, w):
        raise ValueError("假定核边长不可大于输入图像短边")
    if w * h > 1_000_000:
        raise ValueError("已知核正则去模糊最多处理 100 万像素；请先缩放")
    if size == 1:
        return a.copy()
    mask = discrete_psf(mode, size, angle)
    # Place the center at (0, 0) *after* zero-padding to the image grid.
    padded = np.zeros((h, w), np.float32)
    padded[:size, :size] = mask / np.float32(mask.sum())
    r = size // 2
    otf = cv2.dft(np.roll(padded, (-r, -r), axis=(0, 1)), flags=cv2.DFT_COMPLEX_OUTPUT)
    denom = otf[..., 0] ** 2 + otf[..., 1] ** 2 + np.float32(k)
    otf[..., 0] /= denom
    otf[..., 1] /= -denom
    otf[0, 0] = (1, 0)  # do not attenuate the mean
    out = np.empty_like(a)
    for src, dst in (
        [(a, out)]
        if a.ndim == 2
        else [(a[..., i], out[..., i]) for i in range(a.shape[2])]
    ):
        f = cv2.dft(src.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
        recovered = cv2.idft(
            cv2.mulSpectrums(f, otf, 0), flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
        )
        dst[:] = np.clip(np.rint(recovered), 0, 255).astype(np.uint8)
    return out
