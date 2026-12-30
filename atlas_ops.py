"""图鉴新增的颜色、空间、频率和形状实验。所有步骤都可直接提取到独立脚本。"""

import cv2
import numpy as np

from runtime import bgr, gray, roi, stretch
from standard_ops import (
    BGR,
    COLOR,
    FEAT,
    FILTER,
    GEO,
    GRAY,
    MASK,
    MORPH,
    SAME,
    choice,
    num,
    op,
    rectangle,
)


@op(
    COLOR,
    "重排颜色平面",
    "mixChannels",
    "core__array",
    "灰度先扩展至 BGR。逐平面复制，允许重复同一通道或填零。默认交换红蓝。",
    BGR,
    *[
        choice(
            k,
            "输出 " + label,
            default,
            ["B", "G", "R", "零"],
            "选择该输出平面的来源。零对应 fromTo 的负索引。",
        )
        for k, label, default in (
            ("blue", "B", "R"),
            ("green", "G", "G"),
            ("red", "R", "B"),
        )
    ],
)
def mix_planes(a, blue, green, red):
    src = bgr(a)
    out = np.empty_like(src)
    idx = {"B": 0, "G": 1, "R": 2, "零": -1}
    cv2.mixChannels([src], [out], [idx[blue], 0, idx[green], 1, idx[red], 2])
    return out


@op(
    GEO,
    "正弦坐标重映射",
    "remap",
    "imgproc__transform",
    "组合实验。构造目标像素到源坐标的浮点映射，双线性采样，越界按 REFLECT_101 镜像。",
    SAME,
    choice(
        "axis",
        "偏移轴",
        "水平",
        ["水平", "垂直"],
        "水平时源 x 随 y 变化，垂直时源 y 随 x 变化。",
    ),
    num("amplitude", "振幅 px", 12, 0, 128, "源坐标相对目标坐标的最大偏移。"),
    num("period", "周期 px", 96, 4, 1024, "沿另一轴多少像素重复一次波形。"),
)
def wave_remap(a, axis, amplitude, period):
    y, x = np.indices(a.shape[:2], dtype=np.float32)
    if axis == "水平":
        x += amplitude * np.sin(y * (2 * np.pi / period))
    else:
        y += amplitude * np.sin(x * (2 * np.pi / period))
    return cv2.remap(a, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


@op(
    GEO,
    "亚像素取样窗口",
    "getRectSubPix",
    "imgproc__transform",
    "以浮点像素为中心取矩形块。双线性插值，偶数窗口中心位于中间两像素之间，越界复制边缘。",
    SAME,
    num("cx", "中心 X %", 50.5, 0, 100, "从首列到末列，以宽度减一换算。", 0.1),
    num("cy", "中心 Y %", 45.5, 0, 100, "从首行到末行，以高度减一换算。", 0.1),
    num("width", "宽度 %", 42, 1, 100, "按输入宽度取整，最少一列。"),
    num("height", "高度 %", 42, 1, 100, "按输入高度取整，最少一行。"),
)
def subpixel(a, cx, cy, width, height):
    h, w = a.shape[:2]
    center = ((w - 1) * cx / 100, (h - 1) * cy / 100)
    size = (max(1, round(w * width / 100)), max(1, round(h * height / 100)))
    return cv2.getRectSubPix(a, size, center)


@op(
    FILTER,
    "余弦频谱",
    "dct",
    "core__array",
    "灰度浮点 DCT，奇数边在右下复制补偶。输出完整偶数尺寸的 log(1+|系数|) 拉伸图，低频在左上。",
    GRAY,
    choice(
        "dc",
        "直流分量",
        "隐藏",
        ["隐藏", "保留"],
        "隐藏将左上均值项置零，便于观察纹理方向。",
    ),
)
def dct_map(a, dc):
    h, w = a.shape[:2]
    even = cv2.copyMakeBorder(gray(a), 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
    freq = cv2.dct(even.astype(np.float64))
    if dc == "隐藏":
        freq[0, 0] = 0
    return stretch(np.log1p(np.round(np.abs(freq), 5)))


@op(
    FILTER,
    "仅相位重建",
    "idft",
    "core__array",
    "组合实验。对灰度 DFT 去直流，将保留频点幅值归一为 1，逆变换后拉伸至 8 位。观察空间结构。",
    GRAY,
    num(
        "floor",
        "幅度门限 ‰",
        1,
        0,
        200,
        "相对去直流后最大幅值，剔除等于或低于门限的频点及数值噪声。",
    ),
)
def phase_only(a, floor):
    freq = cv2.dft(gray(a).astype(np.float64), flags=cv2.DFT_COMPLEX_OUTPUT)
    freq[0, 0] = 0
    mag = cv2.magnitude(freq[:, :, 0], freq[:, :, 1])
    keep = mag > max(1e-6, float(mag.max()) * floor / 1000)
    freq[~keep] = 0
    np.divide(freq, mag[:, :, None], out=freq, where=keep[:, :, None])
    result = cv2.idft(freq, flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    return stretch(np.round(result, 10))


@op(
    MORPH,
    "击中击不中",
    "morphologyEx",
    "imgproc__filter",
    "亮前景二值化后用四个直角方向的 3×3 有符号核做 MORPH_HITMISS。1 要求前景，−1 要求背景，0 忽略。",
    MASK,
    num("threshold", "灰度门限", 128, 0, 255, "大于门限记为前景。"),
    choice(
        "pattern",
        "结构",
        "凸角",
        ["凸角", "细线端点", "孤立点"],
        "凸角要求中心与两邻边亮、外侧暗。细线仅一个四邻点亮，其余七邻点暗。",
    ),
    num(
        "radius",
        "显示半径 px",
        2,
        0,
        8,
        "0 保留真实命中像素，其余用方核膨胀，方便观察。",
    ),
)
def hitmiss(a, threshold, pattern, radius):
    binary = cv2.threshold(gray(a), threshold, 255, cv2.THRESH_BINARY)[1]
    kernel = -np.ones((3, 3), np.int8)
    kernel[1, 1] = 1
    if pattern == "凸角":
        kernel[1, 2] = kernel[2, 1] = 1
        kernel[2, 2] = kernel[0, 2] = kernel[2, 0] = 0
    elif pattern == "细线端点":
        kernel[1, 2] = 1
    hits = np.zeros_like(binary)
    for i in range(4):
        hits |= cv2.morphologyEx(binary, cv2.MORPH_HITMISS, np.rot90(kernel, i).copy())
    if radius:
        hits = cv2.dilate(hits, np.ones((2 * radius + 1,) * 2, np.uint8))
    return hits


@op(
    FEAT,
    "结构张量方向一致性",
    "cornerEigenValsAndVecs",
    "imgproc__feature",
    "组合实验。取灰度结构张量的两个特征值，用绝对差除以和。单方向边缘亮，平坦或多方向区暗。",
    GRAY,
    num("block", "邻域边长 px", 9, 3, 31, "局部累积范围，梯度使用固定 3×3 Sobel。", 2),
)
def coherence(a, block):
    values = cv2.cornerEigenValsAndVecs(gray(a), block, 3)
    l1, l2 = values[:, :, 0], values[:, :, 1]
    ratio = np.abs(l1 - l2) / (l1 + l2 + 1e-9)
    return np.rint(255 * np.clip(ratio, 0, 1)).astype(np.uint8)


@op(
    FEAT,
    "凸缺陷深度标记",
    "convexityDefects",
    "imgproc__shape",
    "对最大亮外轮廓画青色凸包，橙线标出符合深度的弦，红点为最远凹点。跳过退化或自交轮廓。最多 150 万像素。",
    BGR,
    num("level", "亮区门限", 128, 0, 255, "灰度大于门限为前景，不分析内部孔洞。"),
    num("count", "轮廓上限", 5, 1, 30, "按面积降序，忽略面积小于 16 px² 的轮廓。"),
    num("depth", "最小深度 px", 6, 1, 200, "OpenCV 返回定点深度，先除 256 再筛选。"),
)
def defects(a, level, count, depth):
    if a.shape[0] * a.shape[1] > 1500000:
        raise ValueError("凸缺陷请先缩小至 150 万像素以内")
    out = bgr(a)
    binary = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:count]:
        if len(c) < 4 or cv2.contourArea(c) < 16:
            continue
        hull = cv2.convexHull(c, returnPoints=False)
        if len(hull) < 3:
            continue
        try:
            gaps = cv2.convexityDefects(c, hull)
        except cv2.error:
            continue
        cv2.polylines(out, [c[hull.ravel()]], True, (255, 230, 0), 2)
        if gaps is not None:
            for start, end, far, d in gaps[:, 0]:
                if d >= depth * 256:
                    cv2.line(
                        out, tuple(c[start, 0]), tuple(c[end, 0]), (0, 150, 255), 2
                    )
                    cv2.circle(out, tuple(c[far, 0]), 4, (0, 0, 255), -1)
    return out


@op(
    COLOR,
    "选区颜色反向投影",
    "calcBackProject",
    "imgproc__hist",
    "以矩形 ROI 的 HSV 色相与饱和度联合直方图为模型。按最大箱计数缩放至 255，越亮表示该颜色在选区越常见。灰度图无色彩区分。",
    GRAY,
    *rectangle(35, 25, 25, 35),
    num(
        "bins",
        "色相分箱数",
        24,
        2,
        90,
        "H 范围 [0,180)，S 范围 [0,256) 固定 16 箱。分箱多则颜色容差小。",
    ),
    editor="rect",
)
def backproject(a, x, y, width, height, bins):
    x0, y0, x1, y1 = roi(a, x, y, width, height)
    hsv = cv2.cvtColor(bgr(a), cv2.COLOR_BGR2HSV)
    ranges = [0, 180, 0, 256]
    hist = cv2.calcHist([hsv[y0:y1, x0:x1]], [0, 1], None, [bins, 16], ranges)
    hist = cv2.normalize(hist, None, 255, 0, cv2.NORM_INF)
    return cv2.calcBackProject([hsv], [0, 1], hist, ranges, 1)


@op(
    "双图运算",
    "相位相关平移",
    "phaseCorrelate",
    "imgproc__motion",
    "同尺寸灰度浮点图去均值后估计输入→参考的平移，以 warpAffine 线性插值。只适合平移，周期纹理可能多解。",
    SAME,
    choice(
        "window",
        "加窗",
        "关闭",
        ["关闭", "汉宁窗"],
        "汉宁窗减弱边界突变，但会降低大位移下的重叠。",
    ),
    choice(
        "edge",
        "平移边界",
        "循环",
        ["循环", "填黑"],
        "循环回卷或补零，只影响输出图，不参与估计。",
    ),
    source="同尺寸双图，最短边 ≥ 8 px",
    external=True,
)
def phase_shift(a, window, edge, template_image=None):
    h, w = a.shape[:2]
    if template_image is None or template_image.shape[:2] != (h, w) or min(h, w) < 8:
        raise ValueError("相位相关需要同尺寸参考图，最短边至少 8 像素")

    def plane(img):
        f = gray(img).astype(np.float64)
        if f.max() == f.min():
            raise ValueError("纯色图不能估计平移")
        f -= f.mean()

        # 确保傅里叶平面中心落在整数像素，避免奇数宽高的半像素偏差。
        def extra(n):
            return 2 * cv2.getOptimalDFTSize((n + 1) // 2) - n

        return cv2.copyMakeBorder(f, 0, extra(h), 0, extra(w), cv2.BORDER_CONSTANT)

    left, right = plane(a), plane(template_image)
    win = (
        cv2.createHanningWindow(left.shape[::-1], cv2.CV_64F)
        if window == "汉宁窗"
        else None
    )
    (dx, dy), response = cv2.phaseCorrelate(left, right, win)
    if not np.isfinite([dx, dy, response]).all() or response <= 0:
        raise ValueError("未检测到有效相关峰，请更换参考图")
    border = cv2.BORDER_WRAP if edge == "循环" else cv2.BORDER_CONSTANT
    aligned = cv2.warpAffine(
        a, np.float64([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=border
    )
    return aligned, dict(dx=dx, dy=dy, response=response)


@op(
    MORPH,
    "最近区域分区",
    "distanceTransformWithLabels",
    "imgproc__misc",
    "以阈值连通块为种子，按近似欧氏距离给每个像素分配最近种子。输出为固定种子的伪彩色标签示意，颜色不表示距离。",
    BGR,
    choice(
        "side",
        "种子",
        "亮区",
        ["亮区", "暗区"],
        "亮区取大于门限的像素，暗区取小于等于门限的像素。",
    ),
    num(
        "level", "灰度门限", 190, 0, 255, "相邻种子共用编号。只剩一个连通块时整图同色。"
    ),
)
def voronoi(a, side, level):
    mode = cv2.THRESH_BINARY_INV if side == "亮区" else cv2.THRESH_BINARY
    mask = cv2.threshold(gray(a), level, 255, mode)[1]
    if mask.min() != 0:
        raise ValueError("没有种子，请调整门限或反转种子极性")
    _, labels = cv2.distanceTransformWithLabels(
        mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
    )
    palette = np.random.default_rng(42).integers(
        35, 245, size=(int(labels.max()) + 1, 3), dtype=np.uint8
    )
    return palette[labels]
