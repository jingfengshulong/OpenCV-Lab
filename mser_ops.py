"""Grayscale MSER regions on a bounded analysis grid; this is not text recognition."""

import cv2

from runtime import bgr, bounds, gray
from standard_ops import BGR, FEAT, num, op


@op(
    FEAT,
    "MSER 稳定区域",
    "MSER_create",
    "features2d",
    "在灰度阈值变化时寻找面积相对稳定的亮区与暗区。长边超过 192 px 时先缩图；输出和报告坐标均在分析图上。叠框仅供观察，不代表字符或物体。",
    BGR,
    num(
        "delta", "灰阶间隔", 5, 1, 32, "用于比较区域面积变化的灰阶间隔，不是亮度阈值。"
    ),
    num(
        "min_area",
        "最小面积 (px)",
        12,
        3,
        1024,
        "按分析图上的区域像素数过滤，非外框面积。",
    ),
    num(
        "max_area",
        "最大面积 (px)",
        1024,
        3,
        1024,
        "按分析图上的区域像素数过滤，不能小于最小面积。",
    ),
    num(
        "max_variation",
        "最大面积变化率",
        0.25,
        0.01,
        1,
        "传给 MSER 的稳定性上限；越小通常越严格。",
        0.01,
    ),
    num(
        "show",
        "最多显示区域",
        24,
        1,
        64,
        "按像素面积从大到小取前几项；只影响外框与报告明细，不影响检测。",
    ),
)
def mser_regions(a, delta, min_area, max_area, max_variation, show):
    h, w = a.shape[:2]
    bounds(w, h)
    if min_area > max_area:
        raise ValueError("MSER 最小面积不能超过最大面积")
    scale = min(1, 192 / max(w, h))
    aw, ah = max(1, round(w * scale)), max(1, round(h * scale))
    small = (
        a
        if (aw, ah) == (w, h)
        else cv2.resize(a, (aw, ah), interpolation=cv2.INTER_AREA)
    )
    if min(aw, ah) < 3:
        raise ValueError("MSER 分析图宽高均须至少为 3 px；请裁切或更换输入")
    detector = cv2.MSER_create(delta, min_area, max_area, max_variation)
    regions, boxes = detector.detectRegions(gray(small))
    if len(regions) > 4096:
        raise ValueError("MSER 候选超过 4096 个，请增大最小面积或降低最大面积变化率")
    # Keep coincident boxes: two nested regions can have different pixel sets.
    ranked = sorted(
        (
            (-len(region), int(y), int(x), int(bw), int(bh))
            for region, (x, y, bw, bh) in zip(regions, boxes)
        ),
    )[:show]
    out = bgr(small)
    records = []
    for neg_pixels, y, x, bw, bh in ranked:
        records.append({"pixels": -neg_pixels, "bbox_xywh": [x, y, bw, bh]})
        cv2.rectangle(out, (x, y), (x + bw - 1, y + bh - 1), (0, 190, 255), 1)
    return out, {
        "input_wh": [w, h],
        "analysis_wh": [aw, ah],
        "region_count": len(regions),
        "shown": len(records),
        "regions": records,
    }
