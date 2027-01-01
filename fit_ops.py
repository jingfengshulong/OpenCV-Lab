"""将任意宽高比的输入放入固定大小的模型输入画布。"""

import cv2

from runtime import bounds
from standard_ops import GEO, SAME, choice, num, op


@op(
    GEO,
    "定尺寸适配 · 模型输入",
    "resize",
    "imgproc__transform",
    "固定输出宽高：等比补边保留全图，等比裁切填满画布，或直接拉伸。只改几何，不做归一化。",
    SAME,
    num("width", "目标宽", 224, 1, 4096, "输出像素宽；画布最多 4,194,304 像素。"),
    num("height", "目标高", 224, 1, 4096, "输出像素高。"),
    choice(
        "mode",
        "适配方式",
        "等比补边",
        ["等比补边", "等比裁切", "直接拉伸"],
        "居中放置；奇数余量多出的一像素分配给右或下。",
    ),
    choice(
        "interpolation",
        "插值",
        "线性",
        ["最近邻", "线性", "区域", "三次"],
        "标签图选最近邻；照片缩小时可对比区域插值。",
    ),
    num("fill", "补边灰度", 114, 0, 255, "仅等比补边使用；彩色图三个通道使用相同值。"),
)
def fit_canvas(a, width, height, mode, interpolation, fill):
    bounds(width, height)
    ih, iw = a.shape[:2]
    rw, rh = width, height
    if mode != "直接拉伸":
        width_is_smaller = width * ih <= height * iw
        if width_is_smaller == (mode == "等比补边"):
            rh = max(1, (2 * ih * width + iw) // (2 * iw))
        else:
            rw = max(1, (2 * iw * height + ih) // (2 * ih))
    try:
        bounds(rw, rh)
    except ValueError as exc:
        raise ValueError(
            "等比裁切的中间图超出安全上限，请缩小画布或使用等比补边。"
        ) from exc
    method = {
        "最近邻": cv2.INTER_NEAREST,
        "线性": cv2.INTER_LINEAR,
        "区域": cv2.INTER_AREA,
        "三次": cv2.INTER_CUBIC,
    }[interpolation]
    resized = cv2.resize(a, (rw, rh), interpolation=method)
    dw, dh = width - rw, height - rh
    left, top = max(dw, 0) // 2, max(dh, 0) // 2
    right, bottom = max(dw, 0) - left, max(dh, 0) - top
    x, y = max(-dw, 0) // 2, max(-dh, 0) // 2
    if mode == "等比补边":
        out = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(fill, fill, fill),
        )
    elif mode == "等比裁切":
        out = resized[y : y + height, x : x + width].copy()
    else:
        out = resized
    return out, {
        "input_wh": [iw, ih],
        "resized_wh": [rw, rh],
        "output_wh": [width, height],
        "scale_xy": [rw / iw, rh / ih],
        "pad_ltrb": [left, top, right, bottom],
        "crop_ltrb": [x, y, max(-dw, 0) - x, max(-dh, 0) - y],
        "offset_xy": [left - x, top - y],
        "coordinate_system": "pixel_edges",
    }
