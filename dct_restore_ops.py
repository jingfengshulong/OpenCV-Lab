"""Block DCT coefficient retention (not JPEG encoding)."""

import cv2
import numpy as np

from runtime import bounds
from standard_ops import FILTER, SAME, num, op


def dct8_blocks(blocks, inverse=False):
    """Separable transform across each of the stacked 8×8 blocks."""
    flags = cv2.DCT_ROWS | (cv2.DCT_INVERSE if inverse else 0)
    rows = cv2.dct(np.ascontiguousarray(blocks.reshape(-1, 8)), flags=flags)
    cols = rows.reshape(-1, 8, 8).transpose(0, 2, 1)
    return (
        cv2.dct(np.ascontiguousarray(cols.reshape(-1, 8)), flags=flags)
        .reshape(-1, 8, 8)
        .transpose(0, 2, 1)
        .copy()
    )


@op(
    FILTER,
    "分块 DCT 保留与重建",
    "dct",
    "core__array",
    "每个 8×8 块作 DCT，仅保留左上低频矩形，再作逆 DCT；灰度单通道或 BGR 三通道独立处理，右下复制补齐后裁回原尺寸。不是 JPEG 编码；补齐图最多 150 万像素。",
    SAME,
    num(
        "keep_x",
        "保留横向频率数",
        3,
        1,
        8,
        "每个块的前几列频率（含直流所在列）；增加可保留水平亮度变化。",
    ),
    num(
        "keep_y",
        "保留纵向频率数",
        3,
        1,
        8,
        "每个块的前几行频率（含直流所在行）；1×1 只留块均值，8×8 不删系数。",
    ),
)
def dct_restore(a, keep_x, keep_y):
    import math

    h, w = a.shape[:2]
    bounds(w, h)
    ph, pw = (-h) % 8, (-w) % 8
    bh, bw = (h + ph) // 8, (w + pw) // 8
    if (h + ph) * (w + pw) > 1_500_000:
        raise ValueError("分块 DCT 补齐尺寸最多 150 万像素，请缩小图像")
    channels = 1 if a.ndim == 2 else a.shape[2]
    padded = cv2.copyMakeBorder(a, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
    out = np.empty_like(a)
    energy_by_frequency = np.zeros((8, 8), np.float64)
    for c in range(channels):
        plane = padded if channels == 1 else padded[:, :, c]
        blocks = (
            plane.astype(np.float32)
            .reshape(bh, 8, bw, 8)
            .transpose(0, 2, 1, 3)
            .reshape(-1, 8, 8)
        )
        freq = dct8_blocks(blocks)
        energy_by_frequency += np.einsum("bij,bij->ij", freq, freq, dtype=np.float64)
        freq[:, keep_y:, :] = 0
        freq[:, :, keep_x:] = 0
        restored = (
            dct8_blocks(freq, inverse=True)
            .reshape(bh, bw, 8, 8)
            .transpose(0, 2, 1, 3)
            .reshape(h + ph, w + pw)
        )
        pixels = np.rint(np.clip(restored[:h, :w], 0, 255)).astype(np.uint8)
        if channels == 1:
            out[:] = pixels
        else:
            out[:, :, c] = pixels
    delta = out.astype(np.float32) - a.astype(np.float32)
    mae = float(np.mean(np.abs(delta), dtype=np.float64))
    mse = float(np.mean(np.square(delta), dtype=np.float64))
    blocks_count = bh * bw
    total_energy = float(energy_by_frequency.sum())
    kept_energy = float(energy_by_frequency[:keep_y, :keep_x].sum())
    fractions = (
        energy_by_frequency / total_energy if total_energy else energy_by_frequency
    )
    return out, {
        "input_wh": [w, h],
        "padded_wh": [w + pw, h + ph],
        "block_wh": [8, 8],
        "block_count": blocks_count,
        "channels": channels,
        "retained_coefficients": blocks_count * channels * keep_x * keep_y,
        "total_coefficients": blocks_count * channels * 64,
        "retained_energy_fraction": min(1.0, kept_energy / total_energy)
        if total_energy
        else None,
        "coefficient_energy_fraction_yx": fractions.tolist(),
        "mae": mae,
        "mse": mse,
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else None,
    }
