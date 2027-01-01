"""Paired conjugate notch rejection on the input's unpadded DFT grid."""

import cv2
import numpy as np

from runtime import gray
from standard_ops import FILTER, num, op


@op(
    FILTER,
    "周期条纹陷波",
    "dft",
    "core__array",
    "压低实图频谱中一对指定峰值，不改变其他频点。建议先用频谱找峰，再在原图上陷波，不要把频谱显示图作为输入。",
    "原尺寸灰度",
    num(
        "kx",
        "水平频点 kx",
        24,
        0,
        2048,
        "从频谱中心向右的格数，也就是横跨图宽的周期数；夹到 ⌊宽/2⌋。",
    ),
    num(
        "ky",
        "垂直频点 ky",
        0,
        -2048,
        2048,
        "中心向下为正、向上为负；夹到 ±⌊高/2⌋。镜像的另一峰自动处理。",
    ),
    num(
        "radius",
        "半径（频率格）",
        1,
        0,
        24,
        "0 只选峰值；圆形邻域跨频谱边界环绕，重叠区只作用一次。",
    ),
    num(
        "strength",
        "衰减强度（%）",
        100,
        0,
        100,
        "100 将所选频点清零，50 将幅度减半，0 保留原灰度。",
    ),
    source="不超过 1,048,576 像素的灰度或 BGR 图",
)
def notch_reject(a, kx, ky, radius, strength):
    h, w = a.shape[:2]
    if h * w > 1_048_576:
        raise ValueError("周期条纹陷波最多支持 1,048,576 像素，请先缩小图像")
    g = gray(a)
    x, y = min(kx, w // 2), max(-(h // 2), min(ky, h // 2))
    # Enumerate only small integer disks rather than building two h*w grids.
    # Unique bin IDs avoid double attenuation at overlaps / Nyquist / tiny grids.
    offset = np.arange(-radius, radius + 1, dtype=np.int32)
    j, i = np.nonzero(offset[:, None] ** 2 + offset[None, :] ** 2 <= radius**2)
    xx, yy = (x + offset[i]) % w, (y + offset[j]) % h
    bins = np.union1d(yy * w + xx, (-yy % h) * w + (-xx % w))
    bins = bins[bins != 0] if (x or y) else bins[:0]  # never remove DC
    if strength and bins.size:
        freq = cv2.dft(g.astype(np.float32), flags=cv2.DFT_COMPLEX_OUTPUT)
        freq[bins // w, bins % w] *= (100 - strength) / 100
        spatial = cv2.idft(freq, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
        out = np.clip(np.rint(spatial), 0, 255).astype(np.uint8)
    else:
        out = g.copy()
    return out, dict(
        center_bins=[int(x), int(y)],
        grid_wh=[w, h],
        selected_bins=int(bins.size),
        mean_before=float(g.mean()),
        mean_after=float(out.mean()),
    )
