"""不同尺寸双图的最大外轮廓比较；辅助函数也直接用于独立导出。"""

import cv2
import numpy as np

from pair_math import require_reference
from runtime import bgr, gray
from standard_ops import choice, num, op


def silhouette(image, level, side, label):
    plane = gray(image)
    if plane.size > 1_500_000:
        raise ValueError(f"{label}超过 150 万像素，请先缩小")
    mode = cv2.THRESH_BINARY if side == "亮前景" else cv2.THRESH_BINARY_INV
    mask = cv2.threshold(plane, level, 255, mode)[1]
    active = cv2.countNonZero(mask)
    if not active or active == plane.size:
        raise ValueError(f"{label}分割后为全背景或全前景，请调整阈值和前景极性")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 面积并列时优先左、上；度量使用原始坐标，不使用预览缩放后的轮廓。
    def rank(c):
        x, y, _, _ = cv2.boundingRect(c)
        return -cv2.contourArea(c), x, y

    contour = min(contours, key=rank)
    area = cv2.contourArea(contour)
    if area == 0:
        raise ValueError(f"{label}轮廓退化为点或线，没有可比较的面积")
    x, y, w, h = cv2.boundingRect(contour)
    ih, iw = plane.shape
    return contour, dict(
        size=[iw, ih],
        area_px2=area,
        bbox=[x, y, w, h],
        touches_border=x == 0 or y == 0 or x + w == iw or y + h == ih,
        hu=cv2.HuMoments(cv2.moments(contour)).ravel().tolist(),
    )


def contour_panel(image, contour, color):
    # 仅显示用：按长边缩到不超过 640 像素，避免两张窄长图拼接出巨幅画布。
    h, w = image.shape[:2]
    scale = min(1.0, 640 / max(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    preview = (
        bgr(image)
        if size == (w, h)
        else bgr(cv2.resize(image, size, interpolation=cv2.INTER_AREA))
    )
    preview = cv2.convertScaleAbs(preview, alpha=0.58)
    # 与像素中心坐标一致。两侧可能使用不同的显示比例。
    factor = np.array([size[0] / w, size[1] / h])
    c = np.rint((contour + 0.5) * factor - 0.5).astype(np.int32)
    return cv2.drawContours(preview, [c], -1, color, 2, cv2.LINE_AA)


@op(
    "特征与轮廓",
    "双图剪影比较",
    "matchShapes",
    "imgproc__shape",
    "分别分割两图，以最大外轮廓的 Hu 矩计算形状距离。左侧青色为输入，右侧橙色为参考；越小表示外形越近，不是识别概率。忽略孔洞及内部纹理。",
    "双栏 BGR 标记图（仅末步）",
    num("level", "输入阈值", 127, 0, 255, "输入按灰度分割，亮前景严格大于阈值。"),
    choice(
        "side", "输入极性", "亮前景", ["亮前景", "暗前景"], "暗前景包含等于阈值的像素。"
    ),
    num(
        "ref_level",
        "参考阈值",
        127,
        0,
        255,
        "参考图单独分割，不要求两图亮度或尺寸相同。",
    ),
    choice(
        "ref_side",
        "参考极性",
        "亮前景",
        ["亮前景", "暗前景"],
        "只保留面积最大的外轮廓；若选中背景，请切换极性。",
    ),
    choice(
        "method",
        "距离方法",
        "I1",
        ["I1", "I2", "I3"],
        "对应 CONTOURS_MATCH_I1/I2/I3，I3 以输入为基准，交换两图可能改变结果。不能跨方法比较数值。",
    ),
    external=True,
    source="不同尺寸灰度或 BGR 双图，每图最多 150 万像素",
)
def shape_compare(a, level, side, ref_level, ref_side, method, *, template_image=None):
    ref = require_reference(template_image)
    c1, first = silhouette(a, level, side, "输入图")
    c2, second = silhouette(ref, ref_level, ref_side, "参考图")
    modes = {
        "I1": cv2.CONTOURS_MATCH_I1,
        "I2": cv2.CONTOURS_MATCH_I2,
        "I3": cv2.CONTOURS_MATCH_I3,
    }
    score = cv2.matchShapes(c1, c2, modes[method], 0.0)
    if not np.isfinite(score) or score == np.finfo(np.float64).max:
        raise ValueError("所选轮廓没有可比较的 Hu 矩，请检查分割结果")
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
    return out, dict(distance=score, method=method, source=first, reference=second)
