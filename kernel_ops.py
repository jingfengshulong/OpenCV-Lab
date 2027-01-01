"""可编辑 奇数尺寸相关核，保留浮点响应直到最后一步的显示映射。"""

import cv2
import numpy as np

from runtime import bounds
from standard_ops import FILTER, SAME, choice, num, op

_WEIGHTS = [
    num(
        f"w{r}{c}",
        f"第 {r} 行第 {c} 列",
        val,
        -16,
        16,
        "不翻转核；中心为第 2 行第 2 列。",
        0.25,
    )
    for r, row in enumerate(((0, 0, 0), (-1, 0, 1), (0, 0, 0)), 1)
    for c, val in enumerate(row, 1)
]


@op(
    FILTER,
    "自定义 3×3 核 · 邻域滤波",
    "filter2D",
    "imgproc__filter",
    "逐通道相关，不翻转核。默认取右邻减左邻，平坦处显示中灰；要做数学卷积，先将核旋转 180°。",
    SAME,
    *_WEIGHTS,
    num(
        "divisor",
        "核除数",
        1,
        1,
        64,
        "每格权重先除以此数；例如九格全 1、除数 9 即均值。",
    ),
    num("delta", "响应偏移", 0, -255, 255, "在浮点加权和上加此值，再执行显示映射。"),
    choice(
        "border",
        "边界外像素",
        "镜像（不重复边缘）",
        ["镜像（不重复边缘）", "复制边缘", "常量零"],
        "镜像从边缘内侧取值；复制则重复边缘像素。",
    ),
    choice(
        "display",
        "输出映射",
        "零位居中",
        ["直接截断", "取绝对值", "零位居中"],
        "分别取原响应、绝对值或响应 + 128，再取整并截断到 0–255。",
    ),
)
def custom_filter(
    a, w11, w12, w13, w21, w22, w23, w31, w32, w33, divisor, delta, border, display
):
    weights = [[w11, w12, w13], [w21, w22, w23], [w31, w32, w33]]
    return correlate_square(a, weights, divisor, delta, border, display)


_BINOMIAL = (1, 4, 6, 4, 1)


@op(
    FILTER,
    "自定义 5×5 核 · 邻域滤波",
    "filter2D",
    "imgproc__filter",
    "逐通道相关，不翻转核。默认用两条 [1, 4, 6, 4, 1] 的外积除以 256 进行二项式平滑，可逐格修改。",
    SAME,
    *(
        num(
            f"w{r}{c}",
            f"第 {r} 行第 {c} 列",
            vr * vc,
            -64,
            64,
            "中心为第 3 行第 3 列；负权重用于差分。",
            0.25,
        )
        for r, vr in enumerate(_BINOMIAL, 1)
        for c, vc in enumerate(_BINOMIAL, 1)
    ),
    num("divisor", "核除数", 256, 1, 1600, "每格权重先除以此数；全 1 的均值核用 25。"),
    num("delta", "响应偏移", 0, -255, 255, "加在浮点响应上，位于显示映射之前。"),
    choice(
        "border",
        "边界外像素",
        "镜像（不重复边缘）",
        ["镜像（不重复边缘）", "复制边缘", "常量零"],
        "边缘两格使用所选延拓方式。",
    ),
    choice(
        "display",
        "输出映射",
        "直接截断",
        ["直接截断", "取绝对值", "零位居中"],
        "分别取原响应、绝对值或响应 + 128，再取整并截断到 0–255。",
    ),
)
def custom_filter5(
    a,
    w11,
    w12,
    w13,
    w14,
    w15,
    w21,
    w22,
    w23,
    w24,
    w25,
    w31,
    w32,
    w33,
    w34,
    w35,
    w41,
    w42,
    w43,
    w44,
    w45,
    w51,
    w52,
    w53,
    w54,
    w55,
    divisor,
    delta,
    border,
    display,
):
    weights = [
        [w11, w12, w13, w14, w15],
        [w21, w22, w23, w24, w25],
        [w31, w32, w33, w34, w35],
        [w41, w42, w43, w44, w45],
        [w51, w52, w53, w54, w55],
    ]
    return correlate_square(a, weights, divisor, delta, border, display)


def correlate_square(a, weights, divisor, delta, border, display):
    h, w = a.shape[:2]
    bounds(w, h)
    radius = len(weights) // 2
    kernel = np.float32(weights) / np.float32(divisor)
    border_name = {
        "镜像（不重复边缘）": "BORDER_REFLECT_101",
        "复制边缘": "BORDER_REPLICATE",
        "常量零": "BORDER_CONSTANT",
    }[border]
    flag = getattr(cv2, border_name)
    out = np.empty_like(a)
    lo, hi = float("inf"), -float("inf")
    # Only keep a 128-row response strip + a kernel-radius halo per side, not a full
    # float32 BGR image. The discarded halo prevents artificial internal seams.
    for y in range(0, h, 128):
        end = min(y + 128, h)
        start = max(0, y - radius)
        region = a[start : min(end + radius, h)]
        response = cv2.filter2D(
            region,
            cv2.CV_32F,
            kernel,
            anchor=(radius, radius),
            delta=delta,
            borderType=flag,
        )
        response = response[y - start : end - start]
        lo = min(lo, float(response.min()))
        hi = max(hi, float(response.max()))
        if display == "取绝对值":
            np.abs(response, out=response)
        elif display == "零位居中":
            response += 128
        np.rint(response, out=response)
        np.clip(response, 0, 255, out=response)
        out[y:end] = response
    return out, {
        "function": "cv2.filter2D",
        "operation": "correlation",
        "ddepth": "CV_32F",
        "anchor_xy": [radius, radius],
        "kernel": kernel.tolist(),
        "delta": delta,
        "border_type": border_name,
        "raw_range": [lo, hi],
        "display": display,
    }
