"""Propagate known source pixel colors using OpenCV's nearest-pixel labels."""

import cv2
import numpy as np

from pair_math import same_grid
from runtime import bounds, gray
from standard_ops import SAME, SEG, choice, num, op


@op(
    SEG,
    "参考掩码最近像素传播",
    "distanceTransformWithLabels",
    "imgproc__misc",
    "参考掩码指定输入图中哪些像素已知。使用 DIST_LABEL_PIXEL，每个已知像素独立成种子，把近似欧氏距离最近种子的源灰度/BGR 值复制到未知像素；原种子不变。不是生成式抠图或修复。限 100 万像素。",
    SAME,
    num(
        "ref_level",
        "参考掩码阈值",
        127,
        0,
        255,
        "参考图必须与输入图同尺寸、同坐标系；先转灰度再阈值。",
    ),
    choice(
        "ref_side",
        "已知种子",
        "亮前景",
        ["亮前景", "暗前景"],
        "亮前景取参考灰度 > 阈值，暗前景取 ≤ 阈值；其他像素是待传播区。",
    ),
    external=True,
    source="输入灰度或 BGR + 同尺寸参考掩码",
)
def nearest_seed(a, ref_level, ref_side, *, template_image=None):
    h, w = a.shape[:2]
    bounds(w, h)
    if w * h > 1_000_000:
        raise ValueError("最近像素传播最多 100 万像素，请先缩小图像和参考")
    ref = same_grid(a, template_image)
    g = gray(ref)
    seeds = g > ref_level if ref_side == "亮前景" else g <= ref_level
    known = int(np.count_nonzero(seeds))
    unknown = w * h - known
    if not known:
        raise ValueError("参考掩码没有已知种子，请调整阈值或极性")
    if unknown == 0:
        out = a.copy()
        max_distance = mean_distance = 0.0
    else:
        mask = np.uint8(~seeds)
        distance, labels = cv2.distanceTransformWithLabels(
            mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        # Derive the source value lookup from the actual labels, not an assumed
        # scan order. Every known pixel must have a unique label and all pixels
        # must be assigned one of those labels.
        if (
            labels.shape != (h, w)
            or distance.shape != (h, w)
            or labels.min() < 1
            or labels.max() != known
            or not np.isfinite(distance).all()
            or np.any(distance < 0)
        ):
            raise ValueError("最近像素标签或距离无效")
        seed_labels = labels[seeds]
        if np.any(np.bincount(seed_labels, minlength=known + 1)[1:] != 1):
            raise ValueError("最近像素标签没有逐个对应已知种子")
        values = np.empty((known + 1, *a.shape[2:]), a.dtype)
        values[seed_labels] = a[seeds]
        out = values[labels]
        max_distance = float(distance.max())
        mean_distance = float(np.mean(distance[~seeds], dtype=np.float64))
    changed = out != a
    if changed.ndim == 3:
        changed = np.any(changed, axis=2)
    return out, dict(
        input_wh=[w, h],
        known_pixels=known,
        propagated_pixels=unknown,
        changed_pixels=int(np.count_nonzero(changed)),
        known_fraction=known / (w * h),
        max_approx_distance_px=max_distance,
        mean_propagated_approx_distance_px=mean_distance,
    )
