"""Spatial/global frequency descriptors from the existing square-neighborhood LBP."""

import cv2
import numpy as np

from pair_math import same_grid
from runtime import bounds
from shape_ops import lbp_codes
from standard_ops import FEAT, choice, num, op


def uniform_lbp_lut():
    """Map circularly uniform bit strings to popcount, all others to bin 9."""
    lut = []
    for code in range(256):
        rotated = ((code << 1) | (code >> 7)) & 255
        lut.append(code.bit_count() if (code ^ rotated).bit_count() <= 2 else 9)
    return np.array(lut, np.uint8)


@op(
    FEAT,
    "双图 LBP 纹理直方图比较",
    "calcHist",
    "imgproc__hist",
    "复用局部二值纹理的灰度比较：正方形八邻点、从左上顺时针低位至高位、邻点≥中心+偏移记 1、反射 101 边界，不插值。比较原始 256 类或循环均匀 10 类；可按固定网格拼接归一化频率。预览白色表示同位置编码不同，非直方图距离热图。每图最多 100 万像素。",
    "原尺寸编码不一致二值图（仅末步）",
    num(
        "radius", "网格步长 px", 1, 1, 10, "与局部二值纹理相同；取正方形角点与边中点。"
    ),
    num("offset", "灰度偏移", 0, -50, 50, "邻点 ≥ 中心值加偏移时对应位为 1。"),
    choice(
        "coding",
        "编码类别",
        "原始 256 类",
        ["原始 256 类", "循环均匀 10 类"],
        "循环位跳变≤2 时使用 1 的个数 (0–8)，其他归为 9；仅对八位循环移位不变。",
    ),
    num(
        "grid",
        "每边区域数",
        1,
        1,
        4,
        "1 为全图；2–4 等分空间，每个区域频率归一化后等权拼接。",
    ),
    external=True,
    source="同尺寸、同位置的灰度或 BGR 双图",
)
def lbp_compare(a, radius, offset, coding, grid, *, template_image=None):
    ref = same_grid(a, template_image)
    h, w = a.shape[:2]
    bounds(w, h)
    if w * h > 1_000_000:
        raise ValueError("LBP 直方图比较每张最多 100 万像素，请先缩放")
    if min(w, h) < grid:
        raise ValueError("区域数超过短边像素数，请减少区域数")
    left, right = lbp_codes(a, radius, offset), lbp_codes(ref, radius, offset)
    bins = 256
    if coding == "循环均匀 10 类":
        lut = uniform_lbp_lut()
        left, right = lut[left], lut[right]
        bins = 10

    def descriptor(codes):
        regions = []
        for row in range(grid):
            for col in range(grid):
                # Exact integer edges include every pixel even for odd dimensions.
                patch = codes[
                    row * h // grid : (row + 1) * h // grid,
                    col * w // grid : (col + 1) * w // grid,
                ]
                hist = cv2.calcHist([patch], [0], None, [bins], [0, bins]).ravel()
                regions.append(hist.astype(np.float64) / (patch.size * grid * grid))
        return np.concatenate(regions)

    p, q = descriptor(left), descriptor(right)
    d, s = p - q, p + q
    active = s > 0
    mismatch = cv2.compare(left, right, cv2.CMP_NE)
    count = int(cv2.countNonZero(mismatch))
    return mismatch, {
        "input_wh": [w, h],
        "region_grid_wh": [grid, grid],
        "bins_per_region": bins,
        "descriptor_length": int(p.size),
        "source_frequency_sum": float(p.sum()),
        "reference_frequency_sum": float(q.sum()),
        "l1_distance": float(np.abs(d).sum()),
        "chi_square_symmetric": float(0.5 * np.sum(d[active] ** 2 / s[active])),
        "hellinger_distance": float(
            np.linalg.norm(np.sqrt(p) - np.sqrt(q)) / np.sqrt(2)
        ),
        "histogram_intersection": float(np.minimum(p, q).sum()),
        "mismatch_pixels": count,
        "mismatch_fraction": count / (w * h),
    }
