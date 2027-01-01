"""Reference quantile transfer for uint8 brightness; the two grids may differ."""

import cv2
import numpy as np

from pair_math import require_reference
from runtime import gray
from standard_ops import COLOR, choice, num, op


@op(
    COLOR,
    "参考直方图匹配",
    "LUT",
    "core__array",
    "以参考图的累积分布规定输入亮度，而非向均匀分布做均衡。仅迁移全图亮度分布，不比较物体或对齐位置。",
    "原尺寸，灰度或保留输入颜色",
    choice(
        "mode",
        "输出模式",
        "保留色度",
        ["保留色度", "灰度"],
        "彩色输入只调整 YCrCb 的 Y；选择灰度则输出单通道。",
    ),
    num(
        "strength",
        "匹配强度（%）",
        100,
        0,
        100,
        "在恒等映射与分位数映射之间插值；0 不改变亮度。",
    ),
    external=True,
    source="任意尺寸的输入和参考图，灰度或 BGR",
)
def histogram_match(a, mode, strength, *, template_image=None):
    ref = require_reference(template_image)
    color = mode == "保留色度" and a.ndim == 3
    ycc = cv2.cvtColor(a, cv2.COLOR_BGR2YCrCb) if color else None
    src = ycc[:, :, 0] if color else gray(a)
    target = (
        cv2.cvtColor(ref, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        if mode == "保留色度" and ref.ndim == 3
        else gray(ref)
    )

    def counts(x):
        # Each bin (<= 4,194,304 pixels) is exactly representable as float32.
        return cv2.calcHist([x], [0], None, [256], [0, 256]).ravel().astype(np.int64)

    h_src, h_ref = counts(src), counts(target)
    # Discrete inverse CDF: first target level whose cumulative mass reaches
    # the input rank. Cross-products fit int64; ties never depend on float error.
    ref_scaled = h_ref.cumsum() * src.size
    lut = np.searchsorted(ref_scaled, h_src.cumsum() * target.size, side="left")
    lut = ((lut * strength + np.arange(256) * (100 - strength) + 50) // 100).astype(
        np.uint8
    )
    mapped = cv2.LUT(src, lut)
    if color:
        changed = mapped != src
        if changed.any():
            ycc[:, :, 0] = mapped
            out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
            out[~changed] = a[~changed]  # avoid rounding untouched BGR pixels
            actual = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        else:
            out, actual = a.copy(), src
    else:
        out, actual = mapped, mapped

    def cdf_gap(h):
        return float(np.abs(h.cumsum() * target.size - ref_scaled).max()) / (
            src.size * target.size
        )

    return out, dict(
        cdf_gap_before=cdf_gap(h_src),
        cdf_gap_after=cdf_gap(counts(actual)),
        changed_luma_pixels=int(np.count_nonzero(actual != src)),
        source_levels=int(np.count_nonzero(h_src)),
        reference_levels=int(np.count_nonzero(h_ref)),
    )
