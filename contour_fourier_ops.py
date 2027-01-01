"""Arc-length sampled, scale-normalized paired contour Fourier magnitudes."""

import cv2
import numpy as np

from pair_math import require_reference
from silhouette_ops import contour_panel, silhouette
from standard_ops import FEAT, choice, num, op


def resample_closed_contour(contour, count):
    """Samples at k*perimeter/count along the closed straight-segment polygon."""
    points = contour.reshape(-1, 2).astype(np.float64)
    ends = np.roll(points, -1, axis=0)
    lengths = np.linalg.norm(ends - points, axis=1)
    positive = lengths > 0
    points, ends, lengths = points[positive], ends[positive], lengths[positive]
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    perimeter = float(cumulative[-1])
    if perimeter <= 0 or not np.isfinite(perimeter):
        raise ValueError("轮廓周长退化，无法重采样")
    target = np.arange(count, dtype=np.float64) * (perimeter / count)
    segment = np.searchsorted(cumulative[1:], target, side="right")
    segment = np.minimum(segment, len(lengths) - 1)
    fraction = (target - cumulative[segment]) / lengths[segment]
    return points[segment] + fraction[:, None] * (
        ends[segment] - points[segment]
    ), perimeter


def contour_spectrum(samples, harmonics):
    """Pair ±k DFT energy, with one Nyquist bin, normalized by all non-DC energy."""
    count = len(samples)
    centered = samples - samples.mean(axis=0)
    native = cv2.dft(np.ascontiguousarray(centered.reshape(count, 1, 2)))[:, 0]
    magnitude = np.hypot(native[:, 0], native[:, 1])
    norm = float(np.linalg.norm(magnitude[1:]))
    if not norm or not np.isfinite(norm):
        raise ValueError("轮廓重采样后没有有效的非直流能量")
    indices = np.arange(1, harmonics + 1)
    paired = np.hypot(magnitude[indices], magnitude[-indices])
    if harmonics == count // 2:
        paired[-1] = magnitude[count // 2]  # Nyquist is its own negative frequency.
    return paired / norm


@op(
    FEAT,
    "双图傅里叶轮廓描述子",
    "dft",
    "core__array",
    "分别阈值分割，取最大外轮廓并沿闭合折线等弧长重采样。x+iy 去均值后 DFT，以全部非直流能量归一化、配对正负频率幅值，比较低频向量。忽略内部孔洞/纹理/位置/尺度，理想采样下也忽略旋转、循环起点、轮廓方向及镜像；栅格化与采样会有误差，非识别概率。",
    "双栏 BGR 外轮廓标记图（仅末步）",
    num("level", "输入阈值", 127, 0, 255, "输入按灰度分割，亮前景严格大于阈值。"),
    choice(
        "side", "输入极性", "亮前景", ["亮前景", "暗前景"], "暗前景包含等于阈值的像素。"
    ),
    num("ref_level", "参考阈值", 127, 0, 255, "参考图独立分割，可用不同尺寸。"),
    choice(
        "ref_side",
        "参考极性",
        "亮前景",
        ["亮前景", "暗前景"],
        "取最大面积外轮廓，不分析孔洞。",
    ),
    choice(
        "samples",
        "等弧长采样点",
        "128",
        ["64", "128", "256"],
        "从轮廓起点沿闭合折线均匀采样，不重复终点。",
    ),
    num(
        "harmonics",
        "低频配对数",
        16,
        4,
        32,
        "±k 配对能量按全谱归一化；保留低频对数，64 点时第 32 对仅含 Nyquist。",
        4,
    ),
    external=True,
    source="不同尺寸灰度或 BGR 双图，每图最多 150 万像素",
)
def contour_fourier_compare(
    a, level, side, ref_level, ref_side, samples, harmonics, *, template_image=None
):
    ref = require_reference(template_image)
    c1, first = silhouette(a, level, side, "输入图")
    c2, second = silhouette(ref, ref_level, ref_side, "参考图")
    count = int(samples)
    p, peri1 = resample_closed_contour(c1, count)
    q, peri2 = resample_closed_contour(c2, count)
    u, v = contour_spectrum(p, harmonics), contour_spectrum(q, harmonics)
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    cosine = (
        float(np.clip(np.dot(u, v) / (nu * nv), 0, 1))
        if nu > 1e-12 and nv > 1e-12
        else None
    )
    for info, perimeter, descriptor in ((first, peri1, u), (second, peri2, v)):
        info.pop("hu")  # Hu values are not used by the Fourier descriptor.
        info["perimeter_px"] = perimeter
        info["retained_energy_fraction"] = float(
            np.clip(np.dot(descriptor, descriptor), 0, 1)
        )
        info["paired_magnitudes"] = descriptor.tolist()
    left = contour_panel(a, c1, (225, 232, 60))
    right = contour_panel(ref, c2, (32, 148, 255))
    split = left.shape[1]
    out = np.full(
        (max(left.shape[0], right.shape[0]), split + 2 + right.shape[1], 3),
        30,
        np.uint8,
    )
    out[: left.shape[0], :split] = left
    out[: right.shape[0], split + 2 :] = right
    return out, {
        "source": first,
        "reference": second,
        "sample_count": count,
        "descriptor_length": harmonics,
        "l2_distance": float(np.linalg.norm(u - v)),
        "cosine_similarity": cosine,
        "representation": "paired_non_dc_magnitudes_normalized_by_full_spectrum_l2",
    }
