"""保留真实二值掩码，渲染样式只影响主输出。"""

import cv2
import numpy as np

from runtime import bgr, gray
from standard_ops import SAME, choice, num, op

CAT = "主体与掩码"
BOX = [[1, 0, [[2600, 1300], [7400, 1300], [7400, 8700], [2600, 8700]]]]
SEEDS = [[0, 5, [[900, 1000], [900, 9000]]], [1, 5, [[5000, 3500], [5000, 6500]]]]
INIT = [[3, 0, BOX[0][2]], *SEEDS]


def strokes(default):
    return dict(
        key="marks",
        label="图上标注",
        kind="strokes",
        default=default,
        hint="按画面顺序覆盖。坐标按宽高归一化到 0–10000，半径单位为本步输入像素，0 表示填充多边形。",
    )


def valid_strokes(value):
    if not isinstance(value, list) or len(value) > 100:
        return False
    total = 0
    for mark in value:
        if not isinstance(mark, list) or len(mark) != 3:
            return False
        c, r, pts = mark
        if (
            type(c) is not int
            or not 0 <= c <= 3
            or type(r) is not int
            or not 0 <= r <= 100
        ):
            return False
        if not isinstance(pts, list) or len(pts) < (1 if r else 3):
            return False
        total += len(pts)
        if total > 1800 or any(
            not isinstance(p, list)
            or len(p) != 2
            or any(type(x) is not int or not 0 <= x <= 10000 for x in p)
            for p in pts
        ):
            return False
    return True


def labels(a, marks):
    h, w = a.shape[:2]
    if h * w > 1500000:
        raise ValueError("标注输入最多 150 万像素，请在本步之前缩放")
    canvas = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    for cls, radius, points in marks:
        xy = (np.int32(points) * np.int32([w - 1, h - 1]) + 5000) // 10000
        if radius == 0:
            cv2.fillPoly(canvas, [xy], cls)
        elif len(xy) == 1:
            cv2.circle(canvas, tuple(xy[0]), radius, cls, -1)
        else:
            cv2.polylines(canvas, [xy], False, cls, 2 * radius)
    return canvas


def mask_info(a, m):
    # 按最终二值掩码的像素中心等权统计，坐标保持在本步输入图上。
    moments = cv2.moments(m, binaryImage=True)
    area = int(moments["m00"])
    bbox = list(cv2.boundingRect(m)) if area else None
    edges = []
    if bbox:
        x, y, w, h = bbox
        if x == 0:
            edges.append("left")
        if y == 0:
            edges.append("top")
        if x + w == m.shape[1]:
            edges.append("right")
        if y + h == m.shape[0]:
            edges.append("bottom")
    mean, std = cv2.meanStdDev(a, mask=m)
    return dict(
        mask_pixels=area,
        fraction=area / m.size,
        size=list(m.shape[::-1]),
        bbox=bbox,
        touching_edges=edges,
        centroid=[moments["m10"] / area, moments["m01"] / area] if area else None,
        bbox_fill=area / (bbox[2] * bbox[3]) if bbox else None,
        channels="灰度" if a.ndim == 2 else "BGR",
        mean=mean.ravel().tolist() if area else None,
        std=std.ravel().tolist() if area else None,
    )


def equalize_selection(a, mask):
    selected = mask != 0
    color = a.ndim == 3
    info = dict(plane="Lab L" if color else "灰度", before=None, after=None, changed=0)
    out = a.copy()
    if not selected.any():
        return out, info

    # 压紧选中像素，排除背景和孔洞。彩色只均衡 L，未改动的像素避免颜色往返误差。
    pixels = a[selected]
    if color:
        lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab)
        values = lab[:, :, 0]
    else:
        values = pixels.reshape(-1, 1)
    info["before"] = [int(values.min()), int(values.max())]
    mapped = cv2.equalizeHist(values)
    if color:
        keep = (mapped == values).ravel()
        lab[:, :, 0] = mapped
        result = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR).reshape(-1, 3)
        result[keep] = pixels[keep]
        out[selected] = result
        # 超出可表示色域的颜色会被截断，读数以最终 BGR 转回的 L 为准。
        final = cv2.cvtColor(result.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab)[:, :, 0]
        info["changed"] = int(np.count_nonzero(np.any(result != pixels, axis=1)))
    else:
        out[selected] = mapped.ravel()
        final = mapped
        info["changed"] = int(np.count_nonzero(mapped != values))
    info["after"] = [int(final.min()), int(final.max())]
    return out, info


def show_mask(a, mask, edge, invert, output):
    if edge:
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(edge) + 1,) * 2)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_DILATE if edge > 0 else cv2.MORPH_ERODE,
            se,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    if invert == "反选":
        mask = cv2.bitwise_not(mask)
    info = mask_info(a, mask)
    if output == "二值掩码":
        out = mask
    elif output == "前景黑底":
        out = cv2.copyTo(a, mask)
    elif output == "选区均衡":
        out, info["equalization"] = equalize_selection(a, mask)
    elif output == "叠加检查":
        out = bgr(a)
        tint = np.full_like(out, (159, 215, 18))
        cv2.copyTo(cv2.addWeighted(out, 0.50, tint, 0.50, 0), mask, out)
        border = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        out[border > 0] = (49, 239, 255)
    else:
        if not info["bbox"]:
            raise ValueError("掩码为空，无法透明抠图。请查看二值掩码并修正标注或收缩量")
        out = cv2.cvtColor(bgr(a), cv2.COLOR_BGR2BGRA)
        out[:, :, 3] = mask
        out[mask == 0] = 0
        if output == "紧裁透明":
            x, y, w, h = info["bbox"]
            out = out[y : y + h, x : x + w].copy()
    return out, info, mask


def display_options():
    return (
        num(
            "edge",
            "边界调整 (px)",
            0,
            -20,
            20,
            "负值以椭圆核向内收缩，正值扩张，图外为背景。",
        ),
        choice(
            "invert",
            "选择方向",
            "正常",
            ["正常", "反选"],
            "先调整边界，再交换 0 和 255。",
        ),
        choice(
            "output",
            "输出",
            "二值掩码",
            ["二值掩码", "前景黑底", "选区均衡", "叠加检查", "透明抠图", "紧裁透明"],
            "选区均衡只统计并调整白色区域的灰度或 Lab L，区外不变。叠加和透明图仅用于末步。独立掩码始终保留原尺寸。",
        ),
    )


OUT = "掩码 / 前景 / 选区均衡 / 叠加 / BGRA"


@op(
    CAT,
    "手绘选区",
    "fillPoly",
    "imgproc__draw",
    "用多边形勾勒主体，用画笔补回边缘或挖去孔洞。标注之后可反选。",
    OUT,
    strokes(BOX),
    *display_options(),
)
def paint_mask(a, marks, edge, invert, output):
    # 1 和 3 为前景。未标注的 2 视作背景。
    return show_mask(a, (labels(a, marks) & 1) * 255, edge, invert, output)


@op(
    CAT,
    "标注 GrabCut",
    "grabCut",
    "imgproc__segmentation",
    "四类标注初始化图割。未画区为可能背景，确定类别保持不变。颜色接近时请检查漏选与孔洞。",
    OUT,
    strokes(INIT),
    num(
        "iterations",
        "迭代次数",
        2,
        1,
        5,
        "每轮更新前景与背景模型，更多迭代不保证更好。",
    ),
    *display_options(),
    source="短边 ≥8 px，最多 100 万像素",
)
def seed_cut(a, marks, iterations, edge, invert, output):
    if min(a.shape[:2]) < 8 or a.shape[0] * a.shape[1] > 1000000:
        raise ValueError("标注 GrabCut 短边至少 8 px，最多 100 万像素")
    m = labels(a, marks)
    count = cv2.countNonZero(m & 1)
    if min(count, m.size - count) < 5:
        raise ValueError("前景与背景样本各需至少 5 像素，请补画两类标注")
    image = bgr(a)
    if np.all(cv2.meanStdDev(image)[1] < 1e-6):
        raise ValueError("纯色图缺少分割线索，请改用手绘选区")
    cv2.setRNGSeed(42)
    cv2.grabCut(
        image,
        m,
        None,
        np.zeros((1, 65), np.float64),
        np.zeros((1, 65), np.float64),
        iterations,
        cv2.GC_INIT_WITH_MASK,
    )
    mask = (m & 1) * 255
    if cv2.countNonZero(mask) in (0, m.size):
        raise ValueError("图割未分出两类，请在主体内部和背景各补画确定笔画")
    return show_mask(a, mask, edge, invert, output)


@op(
    CAT,
    "手绘分水岭",
    "watershed",
    "imgproc__segmentation",
    "用确定前景与背景标记两片区域，其余未知像素沿颜色梯度分配。分水岭脊线归入背景。",
    OUT,
    strokes(SEEDS),
    *display_options(),
)
def seed_water(a, marks, edge, invert, output):
    m = labels(a, marks)
    markers = np.zeros(m.shape, np.int32)
    markers[m == 0] = 1
    markers[m == 1] = 2
    if any(not (markers[1:-1, 1:-1] == i).any() for i in (1, 2)):
        raise ValueError("请在图内分别画确定前景和确定背景，避开最外侧一圈")
    cv2.watershed(bgr(a), markers)
    return show_mask(a, np.uint8(markers == 2) * 255, edge, invert, output)


@op(
    CAT,
    "画笔修补",
    "inpaint",
    "photo__inpaint",
    "在前景笔画标出的区域内用邻域重建纹理，适合小划痕。背景笔画取消修补。掩码和统计对应修补前区域。",
    SAME,
    strokes([[1, 3, [[4500, 4200], [5100, 5700]]]]),
    choice(
        "algorithm",
        "修补算法",
        "Telea",
        ["Telea", "Navier-Stokes"],
        "Telea 逐步从边界填入，NS 沿等照度线传播。",
    ),
    num("radius", "邻域半径 (px)", 3, 1, 7, "用于估计受损像素的邻域，过大会模糊。"),
    source="最多 150 万像素",
)
def retouch(a, marks, algorithm, radius):
    m = (labels(a, marks) & 1) * 255
    data = mask_info(a, m)
    if not 0 < data["mask_pixels"] <= min(180000, m.size - 1):
        raise ValueError("请标记 1 至 18 万个修补像素，并保留部分未标区域")
    result = cv2.inpaint(
        a, m, radius, cv2.INPAINT_TELEA if algorithm == "Telea" else cv2.INPAINT_NS
    )
    return result, data, m


@op(
    CAT,
    "参考掩码合成",
    "bitwise_and",
    "core__array",
    "上传同尺寸灰度遮罩，配合手绘选区求交、补选或扣除。参考图的 alpha 在上传时丢弃，需用可见亮度表示遮罩。",
    OUT,
    strokes(BOX),
    num("threshold", "参考灰度阈值", 127, 0, 255, "严格大于此值的参考像素选中。"),
    choice(
        "combine",
        "合成方式",
        "交集",
        ["交集", "并集", "参考减手绘", "异或", "仅参考"],
        "仅参考会忽略所有手绘区域。参考减手绘适合排除遮挡物。",
    ),
    *display_options(),
    source="同尺寸双图，最多 150 万像素",
    external=True,
)
def mask_logic(
    a, marks, threshold, combine, edge, invert, output, *, template_image=None
):
    if template_image is None or a.shape[:2] != template_image.shape[:2]:
        raise ValueError("请上传与本步输入同尺寸的参考掩码（白色选中）")
    draw = (labels(a, marks) & 1) * 255
    ref = cv2.threshold(gray(template_image), threshold, 255, cv2.THRESH_BINARY)[1]
    if combine == "交集":
        ref = cv2.bitwise_and(ref, draw)
    elif combine == "并集":
        ref = cv2.bitwise_or(ref, draw)
    elif combine == "参考减手绘":
        ref = cv2.subtract(ref, draw)
    elif combine == "异或":
        ref = cv2.bitwise_xor(ref, draw)
    return show_mask(a, ref, edge, invert, output)


MASK_HELPERS = {
    k.__name__: (labels, mask_info, equalize_selection, show_mask)
    for k in (paint_mask, seed_cut, seed_water, mask_logic)
}
MASK_HELPERS["retouch"] = (labels, mask_info)
