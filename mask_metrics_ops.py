"""同坐标系中的二值分割评估；完整分辨率、不配准、不缩放。"""

import cv2
import numpy as np

from pair_math import same_grid
from runtime import gray
from standard_ops import choice, num, op

MASK_THRESHOLDS = (
    num("level", "预测阈值", 127, 0, 255, "预测灰度严格大于阈值为亮前景。"),
    choice(
        "side", "预测极性", "亮前景", ["亮前景", "暗前景"], "暗前景包含等于阈值的像素。"
    ),
    num("ref_level", "标注阈值", 127, 0, 255, "标注独立分割，比较前须自行对齐两图。"),
    choice(
        "ref_side", "标注极性", "亮前景", ["亮前景", "暗前景"], "与预测极性可不同。"
    ),
)


@op(
    "特征与轮廓",
    "双图掩码评估",
    "countNonZero",
    "core__array",
    "输入作为预测，参考作为标注，逐像素比较前景。绿=命中、橙=误检、蓝=漏检、深灰=共同背景；衡量分割重叠，不是物体身份分数。",
    "原尺寸 BGR 混淆图（仅末步）",
    *MASK_THRESHOLDS,
    external=True,
    source="同尺寸、已对齐的灰度或 BGR 双图",
)
def mask_metrics(a, level, side, ref_level, ref_side, *, template_image=None):
    ref = same_grid(a, template_image)

    def binary(img, threshold, polarity):
        mode = cv2.THRESH_BINARY if polarity == "亮前景" else cv2.THRESH_BINARY_INV
        return cv2.threshold(gray(img), threshold, 1, mode)[1]

    pred = binary(a, level, side)
    truth = binary(ref, ref_level, ref_side)
    tp = cv2.countNonZero(cv2.bitwise_and(pred, truth))
    fp = cv2.countNonZero(pred) - tp
    fn = cv2.countNonZero(truth) - tp
    tn = pred.size - tp - fp - fn

    def ratio(n, d):
        return n / d if d else None

    # 索引 0/1/2/3 = TN/FP/FN/TP。色板顺序为 BGR，导出的 PNG 使用相同颜色。
    palette = np.array(
        [(44, 40, 36), (32, 140, 255), (235, 143, 49), (118, 190, 55)], np.uint8
    )
    return palette[pred + 2 * truth], dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        iou=ratio(tp, tp + fp + fn),
        dice=ratio(2 * tp, 2 * tp + fp + fn),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
    )


@op(
    "特征与轮廓",
    "双图掩码边界距离",
    "distanceTransform",
    "imgproc__misc",
    "按四邻域取前景内边界，计算双方最近边界像素中心的欧氏距离，保留孔洞边缘。绿=重合、橙=仅预测、蓝=仅标注；不做自动配准。",
    "原尺寸 BGR 边界叠加（仅末步）",
    *MASK_THRESHOLDS,
    num(
        "tolerance",
        "边界容差 px",
        2,
        0,
        128,
        "距离小于或等于此值算命中；只影响两个方向的命中率。",
    ),
    external=True,
    source="已对齐同尺寸灰度或 BGR 双图，最多 150 万像素",
)
def mask_boundary(
    a, level, side, ref_level, ref_side, tolerance, *, template_image=None
):
    ref = same_grid(a, template_image)
    if a.shape[0] * a.shape[1] > 1_500_000:
        raise ValueError("边界距离最多 150 万像素，请先显式缩放两图")
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    def edge(img, threshold, polarity):
        mode = cv2.THRESH_BINARY if polarity == "亮前景" else cv2.THRESH_BINARY_INV
        binary = cv2.threshold(gray(img), threshold, 1, mode)[1]
        interior = cv2.erode(
            binary, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        return binary - interior

    pred, truth = edge(a, level, side), edge(ref, ref_level, ref_side)
    colors = np.array(
        [(44, 40, 36), (32, 140, 255), (235, 143, 49), (118, 190, 55)], np.uint8
    )
    panel = colors[pred + 2 * truth]
    data = dict(
        pred_edge_px=cv2.countNonZero(pred),
        ref_edge_px=cv2.countNonZero(truth),
        hausdorff_px=None,
        hd95_px=None,
        symmetric_mean_px=None,
        pred_within=None,
        ref_within=None,
    )
    if not data["pred_edge_px"] or not data["ref_edge_px"]:
        return panel, data

    def directional(source, target):
        field = cv2.distanceTransform(1 - target, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        values = field[source != 0]
        return (
            float(values.max()),
            float(np.percentile(values, 95)),
            float(values.mean(dtype=np.float64)),
            float(np.count_nonzero(values <= tolerance) / values.size),
        )

    first, second = directional(pred, truth), directional(truth, pred)
    data.update(
        hausdorff_px=max(first[0], second[0]),
        hd95_px=max(first[1], second[1]),
        symmetric_mean_px=(first[2] + second[2]) / 2,
        pred_within=first[3],
        ref_within=second[3],
    )
    return panel, data
