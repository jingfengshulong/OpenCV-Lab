"""主体分析中的颜色、纹理、轮廓和增强实验。"""

import cv2
import numpy as np

from runtime import bgr, gray
from standard_ops import (
    BGR,
    COLOR,
    EDGE,
    FEAT,
    FILTER,
    GRAY,
    MASK,
    MORPH,
    SAME,
    choice,
    num,
    op,
)


@op(
    COLOR,
    "Lab 色距选区",
    "cvtColor",
    "imgproc__color__conversions",
    "用浮点 CIELAB 空间的欧氏距离选择近似色。适合背景色稳定的图片，反光可能超出色距。",
    MASK,
    num("red", "目标 R", 32, 0, 255, "目标红色分量。"),
    num("green", "目标 G", 137, 0, 255, "目标绿色分量。"),
    num("blue", "目标 B", 146, 0, 255, "目标蓝色分量。"),
    num(
        "delta", "色距上限", 30, 0, 180, "保留 ΔE76 不超过此值的像素，不等价于 ΔE2000。"
    ),
)
def lab_key(a, red, green, blue, delta):
    lab = cv2.cvtColor(bgr(a).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    target = cv2.cvtColor(np.float32([[[blue, green, red]]]) / 255, cv2.COLOR_BGR2LAB)[
        0, 0
    ]
    sq = np.sum((lab - target) ** 2, axis=2)
    return cv2.compare(sq, float(delta**2), cv2.CMP_LE)


@op(
    COLOR,
    "分位拉伸",
    "LUT",
    "core__array",
    "按通道剪去极暗、极亮尾部后线性拉伸，减轻离群像素影响。独立拉伸可能改变色相。",
    SAME,
    num("low", "低端截去 (%)", 2, 0, 20, "此分位以下映射到 0。", 0.5),
    num(
        "high",
        "高端截去 (%)",
        2,
        0,
        20,
        "上尾映射到 255。上下分位相同则保留该通道。",
        0.5,
    ),
)
def percent_stretch(a, low, high):
    channels = []
    for ch in cv2.split(a):
        lo, hi = np.percentile(ch, [low, 100 - high])
        if hi <= lo:
            channels.append(ch)
        else:
            lut = (
                np.rint((np.arange(256) - lo) * 255 / (hi - lo))
                .clip(0, 255)
                .astype(np.uint8)
            )
            channels.append(cv2.LUT(ch, lut))
    return cv2.merge(channels)


@op(
    FILTER,
    "保边递归平滑",
    "edgePreservingFilter",
    "photo__render",
    "适合磨砂纹理去细节，颜色跨度大的边缘较易保留。灰度扩展为 BGR。",
    BGR,
    choice(
        "mode",
        "滤波方式",
        "递归",
        ["递归", "归一卷积"],
        "选择 RECURS_FILTER 或 NORMCONV_FILTER。",
    ),
    num("sigma", "空间范围", 40, 1, 160, "sigma_s 越大，参与平滑的空间范围越广。"),
    num(
        "range_sigma",
        "颜色范围",
        0.3,
        0.05,
        1,
        "sigma_r 越大，跨颜色边缘的平滑越明显。",
        0.05,
    ),
)
def preserve(a, mode, sigma, range_sigma):
    if min(a.shape[:2]) < 3:
        raise ValueError("保边滤波短边至少 3 px")
    flag = cv2.RECURS_FILTER if mode == "递归" else cv2.NORMCONV_FILTER
    return cv2.edgePreservingFilter(
        bgr(a), flags=flag, sigma_s=sigma, sigma_r=range_sigma
    )


@op(
    FILTER,
    "均值漂移色块",
    "pyrMeanShiftFiltering",
    "imgproc__filter",
    "联合空间和颜色距离将近似像素平坦化，用于分割前减少小色差。输出色块图，不含区域编号。",
    BGR,
    num("sp", "空间半径 (px)", 8, 1, 20, "特征窗口在图像中的空间搜索半径。"),
    num("sr", "颜色半径", 24, 1, 80, "BGR 空间容许的颜色距离。"),
    num("levels", "最粗层级", 1, 0, 3, "0 仅在原尺寸计算。大半径会显著增加耗时。"),
    source="最多 100 万像素",
)
def shift_regions(a, sp, sr, levels):
    if a.shape[0] * a.shape[1] > 1000000 or min(a.shape[:2]) < 8:
        raise ValueError("均值漂移短边至少 8 px，最多 100 万像素")
    return cv2.pyrMeanShiftFiltering(bgr(a), sp, sr, maxLevel=levels)


@op(
    FILTER,
    "铅笔明暗素描",
    "pencilSketch",
    "photo__render",
    "用非写实渲染观察亮暗转折与外形，白底输出便于查看轮廓。",
    GRAY,
    num("sigma", "空间范围", 50, 1, 140, "控制笔触涉及的空间尺度。"),
    num("tone", "颜色范围", 0.1, 0.05, 1, "越大越允许混合不同颜色。", 0.05),
    num("shade", "明暗系数", 0.03, 0.01, 0.1, "shade_factor 增大会使画面更亮。", 0.01),
)
def sketch(a, sigma, tone, shade):
    if min(a.shape[:2]) < 3:
        raise ValueError("素描短边至少 3 px")
    return cv2.pencilSketch(bgr(a), sigma_s=sigma, sigma_r=tone, shade_factor=shade)[0]


@op(
    EDGE,
    "梯度方向色相",
    "phase",
    "core__array",
    "以 HSV 色相表示亮度上升方向，明度表示强度。向右为 0°，图像 Y 轴向下，顺时针为正。",
    BGR,
    num("floor", "梯度下限", 40, 0, 500, "小于此 Sobel 幅值的像素置黑。"),
    num("gain", "亮度倍率", 0.6, 0.1, 3, "幅值乘倍率再截断到 255。", 0.1),
)
def phase_color(a, floor, gain):
    g = gray(a)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.sqrt(dx.astype(np.float64) ** 2 + dy.astype(np.float64) ** 2)
    hue = np.uint8(np.round(cv2.phase(dx, dy, angleInDegrees=True), 3) / 2) % 180
    value = np.uint8(np.where(mag >= floor, np.minimum(np.rint(mag * gain), 255), 0))
    return cv2.cvtColor(
        cv2.merge([hue, np.full_like(hue, 255), value]), cv2.COLOR_HSV2BGR
    )


@op(
    FEAT,
    "局部二值纹理",
    "compare",
    "core__array",
    "将八邻点与中心灰度比较，从左上顺时针编码到低位至高位。灰度值是纹理码，不代表强度。",
    GRAY,
    num(
        "radius", "网格步长 (px)", 1, 1, 10, "取正方形的角点与边中点，边界作反射填充。"
    ),
    num("offset", "灰度偏移", 0, -50, 50, "邻点 ≥ 中心值加偏移时对应位为 1。"),
)
def texture_code(a, radius, offset):
    return lbp_codes(a, radius, offset)


def lbp_codes(a, radius, offset):
    g = gray(a).astype(np.int16)
    h, w = g.shape
    ext = cv2.copyMakeBorder(g, radius, radius, radius, radius, cv2.BORDER_REFLECT_101)
    out = np.zeros((h, w), np.uint8)
    for i, (x, y) in enumerate(
        [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    ):
        v = ext[y * radius : y * radius + h, x * radius : x * radius + w]
        out |= cv2.compare(v, g + offset, cv2.CMP_GE) & (1 << i)
    return out


@op(
    MORPH,
    "凸包实心包络",
    "convexHull",
    "imgproc__shape",
    "把阈值轮廓填成凸形遮罩，补齐缺口与孔洞。可选联合包络，可能连起无关物体。",
    MASK,
    num("level", "前景阈值", 127, 0, 255, "灰度严格大于阈值为前景。"),
    num("area", "最小轮廓面积", 100, 0, 30000, "按外轮廓几何面积筛选，单位 px²。"),
    choice(
        "group",
        "包络范围",
        "分别",
        ["分别", "联合"],
        "联合模式以所有合格轮廓点求一个凸包。",
    ),
    source="最多 150 万像素",
)
def hull_mask(a, level, area, group):
    if a.shape[0] * a.shape[1] > 1500000:
        raise ValueError("凸包输入最多 150 万像素")
    mask = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    curves = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    curves = [c for c in curves if len(c) >= 3 and cv2.contourArea(c) >= area]
    if group == "联合" and curves:
        curves = [np.concatenate(curves)]
    out = np.zeros_like(mask)
    for c in curves:
        cv2.fillConvexPoly(out, cv2.convexHull(c), 255)
    return out


@op(
    FEAT,
    "椭圆拟合",
    "fitEllipse",
    "imgproc__shape",
    "为圆孔及近似椭圆轮廓拟合长短轴，橙色轮廓与青色椭圆便于比较偏离程度。报告圆心、长短轴直径和长轴方向；未找到时保留底图。",
    BGR,
    num("level", "前景阈值", 127, 0, 255, "对亮区及内部孔洞边界取点。"),
    num(
        "area",
        "最小面积 (px²)",
        120,
        1,
        30000,
        "忽略小于此面积的轮廓和少于五点的轮廓。",
    ),
    num("limit", "最多绘制", 12, 1, 60, "取面积靠前的合格轮廓。"),
    source="最多 150 万像素",
)
def ellipse_fit(a, level, area, limit):
    if a.shape[0] * a.shape[1] > 1500000:
        raise ValueError("椭圆拟合输入最多 150 万像素")
    mask = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    curves = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    selected = [c for c in curves if len(c) >= 5 and cv2.contourArea(c) >= area]
    out = bgr(a)
    candidates = sorted(selected, key=cv2.contourArea, reverse=True)[:limit]
    records = []
    for c in candidates:
        try:
            e = cv2.fitEllipse(c)
        except cv2.error:
            continue
        (x, y), (width, height), angle = e
        if not (
            np.isfinite([x, y, width, height, angle]).all()
            and min(width, height) > 0
            and max(width, height) < 4 * max(mask.shape)
            and max(abs(x), abs(y))
            < 32768  # stay within OpenCV fixed-point drawing range
        ):
            continue
        cv2.drawContours(out, [c], -1, (0, 132, 241), 1)
        cv2.ellipse(out, e, (188, 230, 22), 2, cv2.LINE_AA)
        major, minor = max(width, height), min(width, height)
        orientation = (
            None if major == minor else (angle + (90 if height > width else 0)) % 180
        )
        records.append(
            {
                "contour_points": len(c),
                "contour_area_px2": cv2.contourArea(c),
                "center_xy": [x, y],
                "major_diameter_px": major,
                "minor_diameter_px": minor,
                "major_orientation_deg": orientation,
                "minor_major_ratio": minor / major,
                "drawn_size_wh": [width, height],
                "drawn_angle_deg": angle,
            }
        )
    return out, {
        "input_wh": [a.shape[1], a.shape[0]],
        "coordinate_system": "pixel_centers_xy_right_down",
        "orientation_convention": "clockwise_from_positive_x_mod_180",
        "contour_count": len(curves),
        "eligible_count": len(selected),
        "examined_count": len(candidates),
        "drawn_count": len(records),
        "rejected_fit_count": len(candidates) - len(records),
        "detail_limit": limit,
        "truncated": len(selected) > limit,
        "ellipses": records,
    }
