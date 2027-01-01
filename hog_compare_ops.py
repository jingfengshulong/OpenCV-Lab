"""Compare actual OpenCV block-normalized HOG vectors on identically cropped grids."""

import cv2
import numpy as np

from pair_math import same_grid
from runtime import bounds, gray
from standard_ops import FEAT, num, op


@op(
    FEAT,
    "双图 HOG 描述子比较",
    "HOGDescriptor",
    "objdetect",
    "同尺寸双图转灰度，明确裁去右/下不足整格的像素。原生 HOGDescriptor.compute 使用 2×2 格的重叠块、单格步长、无符号方向与 L2-Hys 归一化。比较完整向量的余弦、L2 距离；预览仅为有效区域灰度绝对差，不是 HOG 差异图。非配准、非身份或匹配概率。每图最多 100 万像素、每个向量最多 50 万元素。",
    "共同裁切尺寸的灰度绝对差（仅末步）",
    num(
        "cell",
        "单元格边长 px",
        16,
        8,
        32,
        "块为 2×2 格，块步长为 1 格；裁切后每边须至少含 2 格。",
        8,
    ),
    num("bins", "方向分箱数", 9, 4, 12, "无符号梯度分箱，0–180°。"),
    external=True,
    source="同尺寸、同位置的灰度或 BGR 双图",
)
def hog_compare(a, cell, bins, *, template_image=None):
    ref = same_grid(a, template_image)
    h, w = a.shape[:2]
    bounds(w, h)
    if w * h > 1_000_000:
        raise ValueError("HOG 描述子比较每张最多 100 万像素，请先缩放")
    nx, ny = w // cell, h // cell
    if min(nx, ny) < 2:
        raise ValueError("HOG 描述子比较需要每边至少两个完整单元格，请减小格边长或换图")
    cw, ch = nx * cell, ny * cell
    expected = (nx - 1) * (ny - 1) * 4 * bins
    if expected > 500_000:
        raise ValueError("HOG 描述子每个向量最多 50 万元素，请增大格边长或减少分箱")
    left = np.ascontiguousarray(gray(a)[:ch, :cw])
    right = np.ascontiguousarray(gray(ref)[:ch, :cw])
    hog = cv2.HOGDescriptor(
        (cw, ch),
        (2 * cell, 2 * cell),
        (cell, cell),
        (cell, cell),
        bins,
        1,
        -1.0,
        cv2.HOGDescriptor_L2Hys,
        0.2,
        False,
        64,
        False,
    )
    u = hog.compute(left).ravel().astype(np.float64)
    v = hog.compute(right).ravel().astype(np.float64)
    if len(u) != expected or len(v) != expected:
        raise ValueError("原生 HOG 描述子长度与网格不一致")
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    cosine = float(np.clip(np.dot(u, v) / (nu * nv), -1, 1)) if nu and nv else None
    return cv2.absdiff(left, right), {
        "input_wh": [w, h],
        "used_wh": [cw, ch],
        "discarded_right_bottom": [w - cw, h - ch],
        "block_grid_wh": [nx - 1, ny - 1],
        "descriptor_length": expected,
        "source_norm": nu,
        "reference_norm": nv,
        "cosine_similarity": cosine,
        "l2_distance": float(np.linalg.norm(u - v)),
        "normalization": "L2-Hys",
        "gamma_correction": False,
        "signed_gradient": False,
    }
