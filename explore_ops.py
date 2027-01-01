"""用于光照、纹理、形状分析和分割的扩展算子。实现与独立脚本共用。"""

import cv2
import numpy as np

from runtime import bgr, bounds, gray, stretch
from standard_ops import (
    BGR,
    COLOR,
    CORE,
    CVT,
    EDGE,
    FEAT,
    FILT,
    FILTER,
    GEO,
    GRAY,
    MASK,
    MISC,
    MORPH,
    SAME,
    SEG,
    SHAPE,
    TRANS,
    area,
    choice,
    kernel,
    level,
    num,
    op,
    segment_record,
)


@op(
    COLOR,
    "色相与饱和度",
    "cvtColor",
    CVT,
    "在 HSV 中循环平移色相并调节饱和度，保留明度，再转回 BGR。灰度图无色相可变。",
    BGR,
    num(
        "degrees",
        "色相偏移 °",
        40,
        -180,
        180,
        "每 2° 对应 OpenCV 的 1 个 H 单位，超过范围环绕。",
        2,
    ),
    num(
        "saturation", "饱和度倍率", 1.1, 0, 3, "0 去色，超过 255 的饱和度会截断。", 0.05
    ),
)
def tint(a, degrees, saturation):
    h, s, v = cv2.split(cv2.cvtColor(bgr(a), cv2.COLOR_BGR2HSV))
    h = ((h.astype(np.int16) + degrees // 2) % 180).astype(np.uint8)
    s = cv2.convertScaleAbs(s, alpha=saturation)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)


@op(
    COLOR,
    "灰世界白平衡",
    "mean",
    CORE,
    "假设全图平均颜色中性，按三通道均值调节增益。大面积单色场景可能产生色偏。",
    BGR,
    num("strength", "校正强度 %", 90, 0, 100, "0 保留输入；100 采用估计增益。"),
    num("limit", "增益上限", 2.0, 1, 5, "防止近空通道被过度放大。", 0.1),
)
def white_balance(a, strength, limit):
    color = bgr(a)
    means = cv2.mean(color)[:3]
    target = sum(means) / 3
    channels = []
    for c, m in zip(cv2.split(color), means):
        ratio = min(limit, target / m) if m else 1
        channels.append(cv2.convertScaleAbs(c, alpha=1 + (ratio - 1) * strength / 100))
    return cv2.merge(channels)


@op(
    COLOR,
    "归一化色度",
    "divide",
    CORE,
    "用各通道占 B+G+R 的比例表示颜色。可削弱整体亮度差异，也会放大暗部噪声。",
    BGR,
    num("floor", "最低亮度和", 30, 0, 765, "通道和低于此值的像素置黑。纯黑始终为黑。"),
)
def chromaticity(a, floor):
    color = bgr(a)
    total = color.sum(axis=2, dtype=np.float32)
    denom = np.maximum(total, 1)
    planes = [
        cv2.divide(c, denom, scale=255, dtype=cv2.CV_8U) for c in cv2.split(color)
    ]
    result = cv2.merge(planes)
    result[total < floor] = 0
    return result


@op(
    COLOR,
    "色彩空间并排图",
    "cvtColor",
    CVT,
    "三张 256×256 的灰度缩略图从左到右显示编码通道，几何比例会改变。HSV 的 H 放大到 0–255。",
    GRAY,
    choice(
        "space",
        "通道顺序",
        "Lab",
        ["HSV", "Lab", "YCrCb", "BGR"],
        "依次为 H/S/V、L/a/b、Y/Cr/Cb 或 B/G/R。色度中点约为 128。",
    ),
)
def color_atlas(a, space):
    color = bgr(a)
    codes = {
        "HSV": cv2.COLOR_BGR2HSV,
        "Lab": cv2.COLOR_BGR2Lab,
        "YCrCb": cv2.COLOR_BGR2YCrCb,
    }
    if space != "BGR":
        color = cv2.cvtColor(color, codes[space])
    planes = list(cv2.split(color))
    if space == "HSV":
        planes[0] = cv2.convertScaleAbs(planes[0], alpha=255 / 179)
    return cv2.hconcat(
        [cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA) for c in planes]
    )


@op(
    FILTER,
    "单尺度 Retinex",
    "log",
    CORE,
    "用灰度与其高斯平滑结果的对数差强调相对反射变化，零响应显示为中灰。边缘可能出现光晕。",
    GRAY,
    num("sigma", "背景尺度 σ · px", 12, 1, 35, "值越大，保留的中尺度结构越多。"),
    num("gain", "对数差增益", 100, 10, 300, "放大自然对数差后加 128，再截断到 8 位。"),
)
def retinex(a, sigma, gain):
    g = np.float32(gray(a)) + 1
    background = cv2.GaussianBlur(g, (0, 0), sigma)
    response = cv2.log(g) - cv2.log(background)
    return np.rint(128 + gain * response).clip(0, 255).astype(np.uint8)


@op(
    FILTER,
    "平场光照校正",
    "divide",
    CORE,
    "灰度图除以大窗口局部均值，适合浅色纸张的渐变阴影。窗口应宽于笔画。",
    GRAY,
    kernel(61, 201),
    num(
        "target",
        "背景目标灰度",
        205,
        10,
        255,
        "均匀非黑区域映射到此亮度，极暗区域可能放大噪声。",
    ),
)
def flat_field(a, k, target):
    g = gray(a)
    background = cv2.boxFilter(g, cv2.CV_32F, (k, k))
    return cv2.divide(g, np.maximum(background, 1), scale=target, dtype=cv2.CV_8U)


@op(
    EDGE,
    "Sauvola 文档二值化",
    "sqrBoxFilter",
    FILT,
    "按局部均值 m、标准差 s 和因子 k 计算阈值 m×[1+k×(s/128−1)]。低于阈值的暗字显示为白色。",
    MASK,
    kernel(31, 101),
    num(
        "weight",
        "因子 k",
        0.22,
        0.0,
        1.0,
        "在低对比区域，增大 k 会降低阈值，保留更暗的笔画。",
        0.01,
    ),
)
def sauvola(a, k, weight):
    g = gray(a)
    mean = cv2.boxFilter(g, cv2.CV_32F, (k, k))
    sq = cv2.sqrBoxFilter(g, cv2.CV_32F, (k, k))
    std = cv2.sqrt(np.maximum(sq - mean * mean, 0))
    return cv2.compare(np.float32(g), mean * (1 + weight * (std / 128 - 1)), cv2.CMP_LT)


@op(
    EDGE,
    "灰度滞后阈值",
    "connectedComponents",
    SHAPE,
    "灰度达到高阈值的种子向低阈值连通区域扩展。直接分析亮度，不计算梯度。",
    MASK,
    num("low", "候选下限", 100, 0, 255, "亮度低于此值的像素不能连接。"),
    num("high", "种子下限", 200, 0, 255, "必须高于候选下限。"),
    choice("connect", "连通方式", "8", ["4", "8"], "8 邻域允许通过对角像素连接。"),
)
def hysteresis(a, low, high, connect):
    if high <= low:
        raise ValueError("种子下限必须高于候选下限")
    g = gray(a)
    n, labels = cv2.connectedComponents(
        (g >= low).astype(np.uint8), connectivity=int(connect)
    )
    keep = np.zeros(n, np.uint8)
    keep[labels[g >= high]] = 255
    return keep[labels]


@op(
    FILTER,
    "Gabor 方向纹理",
    "getGaborKernel",
    FILT,
    "用零均值 Gabor 核提取指定方向与周期的灰度纹理。绝对响应按本图范围归一化。",
    GRAY,
    num("angle", "法线角度 °", 0, 0, 175, "0° 对竖条敏感，90° 对横条敏感。", 5),
    num("period", "波长 px", 10, 3, 32, "设为相邻条纹间距附近以增强响应。"),
    num("sigma", "包络 σ · px", 5, 1, 10, "越大涵盖的条纹越多，核固定 31×31。"),
)
def gabor(a, angle, period, sigma):
    kernel = cv2.getGaborKernel(
        (31, 31), sigma, np.deg2rad(angle), period, 0.7, 0, ktype=cv2.CV_32F
    )
    kernel -= kernel.mean()
    return stretch(np.abs(cv2.filter2D(gray(a), cv2.CV_32F, kernel)))


@op(
    FILTER,
    "局部标准差",
    "sqrBoxFilter",
    FILT,
    "用滑动窗口灰度标准差刻画纹理与局部对比度，平坦区域接近黑色。",
    GRAY,
    kernel(11, 81),
    num("gain", "标准差增益", 3.0, 0.5, 12, "每单位标准差对应的输出灰度增量。", 0.5),
)
def local_std(a, k, gain):
    g = gray(a)
    mean = cv2.boxFilter(g, cv2.CV_32F, (k, k))
    sq = cv2.sqrBoxFilter(g, cv2.CV_32F, (k, k))
    return cv2.convertScaleAbs(cv2.sqrt(np.maximum(sq - mean * mean, 0)), alpha=gain)


@op(
    GEO,
    "高斯金字塔",
    "pyrDown",
    FILT,
    "每层先用 5×5 核低通再隔点降采样。输出该层实际尺寸，每轴除二向上取整。",
    SAME,
    num("layers", "下降层数", 2, 1, 6, "每增加一层，像素总数约为原来的四分之一。"),
)
def gaussian_pyramid(a, layers):
    for _ in range(layers):
        if min(a.shape[:2]) < 2:
            raise ValueError("层数过多，本层短边已为 1")
        a = cv2.pyrDown(a)
    return a


@op(
    FILTER,
    "拉普拉斯金字塔细节",
    "pyrUp",
    FILT,
    "取指定灰度层与下一层上采样重建图的有符号差。中灰表示零，亮暗对应正负细节。",
    GRAY,
    num("layer", "细节层", 0, 0, 5, "第 0 层为原图尺寸，每升一层分辨率约减半。"),
    num("gain", "残差增益", 3.0, 0.5, 12, "差值乘增益后加 128。", 0.5),
)
def pyramid_detail(a, layer, gain):
    g = gray(a)
    for _ in range(layer):
        if min(g.shape) < 2:
            raise ValueError("图像太小，请减少层数")
        g = cv2.pyrDown(g)
    if min(g.shape) < 2:
        raise ValueError("本层尺寸不足以重建")
    coarse = cv2.pyrUp(cv2.pyrDown(g), dstsize=(g.shape[1], g.shape[0]))
    return np.rint((np.float32(g) - coarse) * gain + 128).clip(0, 255).astype(np.uint8)


@op(
    GEO,
    "径向畸变映射",
    "remap",
    TRANS,
    "从输出点反查输入坐标，半对角线为单位半径。可手动抵消桶形或枕形变形，无需标定文件。",
    SAME,
    num(
        "k1",
        "径向系数",
        0.25,
        -0.30,
        0.80,
        "输入半径 r × (1+k1×r²)。正值向更远处采样，边缘可能超出画面。",
        0.01,
    ),
    choice("edge", "超界像素", "填黑", ["填黑", "镜像"], "镜像延拓可能引入重复结构。"),
)
def radial(a, k1, edge):
    h, w = a.shape[:2]
    x = np.arange(w, dtype=np.float32) - (w - 1) / 2
    y = np.arange(h, dtype=np.float32)[:, None] - (h - 1) / 2
    f = 1 + k1 * (x * x + y * y) / max(1, ((w - 1) ** 2 + (h - 1) ** 2) / 4)
    border = cv2.BORDER_CONSTANT if edge == "填黑" else cv2.BORDER_REFLECT_101
    return cv2.remap(
        a, x * f + (w - 1) / 2, y * f + (h - 1) / 2, cv2.INTER_LINEAR, borderMode=border
    )


@op(
    GEO,
    "前景主轴对齐",
    "moments",
    SHAPE,
    "对所有过阈值像素计算二阶中心矩，围绕前景质心将主轴旋到水平方向。保留画布，方向有 180° 歧义。",
    SAME,
    level,
    choice(
        "polarity", "前景", "亮", ["亮", "暗"], "亮取大于阈值的部分，暗取其余部分。"
    ),
    choice(
        "target",
        "对齐到",
        "水平",
        ["水平", "竖直"],
        "近似圆形的主轴不稳定，完全对称时会提示错误。",
    ),
)
def align_axis(a, level, polarity, target):
    mask = cv2.threshold(
        gray(a),
        level,
        255,
        cv2.THRESH_BINARY if polarity == "亮" else cv2.THRESH_BINARY_INV,
    )[1]
    m = cv2.moments(mask, binaryImage=True)
    diff = m["mu20"] - m["mu02"]
    cross = 2 * m["mu11"]
    if not m["m00"] or np.hypot(diff, cross) < 1e-6:
        raise ValueError("前景为空或主轴不确定，请调整阈值")
    angle = np.degrees(np.arctan2(cross, diff)) / 2
    if target == "竖直":
        angle -= 90
    center = m["m10"] / m["m00"], m["m01"] / m["m00"]
    return cv2.warpAffine(
        a, cv2.getRotationMatrix2D(center, angle, 1), (a.shape[1], a.shape[0])
    )


@op(
    GEO,
    "边界扩展",
    "copyMakeBorder",
    CORE,
    "给画布四边增加相同像素宽度。观察不同外推方式对后续卷积和边缘检测的影响。",
    SAME,
    num(
        "margin",
        "每边宽度 px",
        28,
        1,
        300,
        "输出宽和高各增加两倍宽度，仍受尺寸上限约束。",
    ),
    choice(
        "mode",
        "外推方式",
        "镜像",
        ["镜像", "复制", "周期", "常量"],
        "镜像不重复端点；复制使用最近的边界像素。",
    ),
    num("value", "常量亮度", 0, 0, 255, "仅常量模式有效，三通道使用同一值。"),
)
def border(a, margin, mode, value):
    h, w = a.shape[:2]
    bounds(w + 2 * margin, h + 2 * margin)
    modes = {
        "镜像": cv2.BORDER_REFLECT_101,
        "复制": cv2.BORDER_REPLICATE,
        "周期": cv2.BORDER_WRAP,
        "常量": cv2.BORDER_CONSTANT,
    }
    return cv2.copyMakeBorder(
        a, margin, margin, margin, margin, modes[mode], value=(value,) * 3
    )


@op(
    FEAT,
    "轮廓几何测量",
    "minEnclosingCircle",
    SHAPE,
    "灰度分割后分析外轮廓。A 为几何面积 px²，P 为闭合周长 px，R 为最小包围圆半径 px，孔洞不扣除，几何面积不同于像素数；可导出标注轮廓的形状与位置。限 150 万像素。",
    BGR,
    level,
    area,
    num("count", "最多标注", 5, 1, 30, "按轮廓面积从大到小保留。"),
    choice(
        "shape",
        "参照几何",
        "最小包围圆",
        ["最小包围圆", "等效面积圆"],
        "等效圆中心为轮廓质心，半径使圆面积与轮廓面积相同，文字 R 始终为包围圆半径。",
    ),
)
def measure(a, level, area, count, shape):
    h, w = a.shape[:2]
    if h * w > 1_500_000:
        raise ValueError("几何测量请先缩至 150 万像素内")
    mask = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    curves, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = bgr(a)
    rows = []
    for c in sorted(curves, key=cv2.contourArea, reverse=True)[:count]:
        size = cv2.contourArea(c)
        if size < area or size == 0:
            break
        length = cv2.arcLength(c, True)
        (x, y), r = cv2.minEnclosingCircle(c)
        m = cv2.moments(c)
        centroid = [m["m10"] / m["m00"], m["m01"] / m["m00"]]
        rows.append(
            {
                "area_px2": size,
                "perimeter_px": length,
                "enclosing_center_xy": [x, y],
                "enclosing_radius_px": r,
                "centroid_xy": centroid,
                "bbox_xywh": list(cv2.boundingRect(c)),
                "circularity": float(4 * np.pi * size / length**2),
                "solidity": size / cv2.contourArea(cv2.convexHull(c)),
            }
        )
        shown = r
        if shape == "等效面积圆":
            x, y = centroid
            shown = np.sqrt(size / np.pi)
        cv2.drawContours(out, [c], -1, (48, 40, 240), 2)
        cv2.circle(
            out, (round(x), round(y)), round(shown), (250, 206, 30), 2, cv2.LINE_AA
        )
        label = f"A {size:.0f}  P {length:.1f}  R {r:.1f}"
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
        origin = (
            max(1, min(w - tw - 2, round(x - tw / 2))),
            max(13, min(h - 3, round(y))),
        )
        for color, thickness in [((0, 0, 0), 3), ((255, 255, 255), 1)]:
            cv2.putText(
                out,
                label,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                thickness,
                cv2.LINE_AA,
            )
    return out, {"external_count": len(curves), "contours": rows}


@op(
    MORPH,
    "孔洞填充",
    "floodFill",
    MISC,
    "将亮前景二值化，从外加黑边漫水标记外部背景，再填补未连到画面外的孔洞。",
    MASK,
    level,
    choice("connect", "背景连通性", "4", ["4", "8"], "8 邻域允许沿对角线连通外部。"),
    choice(
        "output",
        "输出",
        "填充结果",
        ["填充结果", "仅孔洞"],
        "仅孔洞可用于独立测量内部缺口。",
    ),
)
def fill_holes(a, level, connect, output):
    mask = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    outside = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(outside, None, (0, 0), 255, flags=int(connect))
    holes = cv2.bitwise_not(outside[1:-1, 1:-1])
    return holes if output == "仅孔洞" else cv2.bitwise_or(mask, holes)


@op(
    MORPH,
    "形态学骨架",
    "erode",
    FILT,
    "逐层腐蚀并累加每层减去开运算的残差。保留中心结构，结果不保证连通或仅一像素宽。限 100 万像素。",
    MASK,
    level,
    choice(
        "shape", "邻域", "十字", ["十字", "矩形"], "3×3 结构元素决定骨架的距离度量。"
    ),
    num(
        "limit",
        "最大层数",
        128,
        1,
        512,
        "达到上限即停，厚度较大的物体可能仅保留部分骨架。",
    ),
)
def skeleton(a, level, shape, limit):
    g = gray(a)
    if g.size > 1_000_000:
        raise ValueError("骨架请先缩小至 100 万像素内")
    m = cv2.threshold(g, level, 255, cv2.THRESH_BINARY)[1]
    k = cv2.getStructuringElement(
        cv2.MORPH_CROSS if shape == "十字" else cv2.MORPH_RECT, (3, 3)
    )
    out = np.zeros_like(g)
    for _ in range(limit):
        eroded = cv2.erode(m, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        opened = cv2.dilate(eroded, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        cv2.bitwise_or(out, cv2.subtract(m, opened), dst=out)
        m = eroded
        if not cv2.countNonZero(m):
            break
    return out


@op(
    SEG,
    "标记分水岭",
    "watershed",
    "imgproc__segmentation",
    "阈值提取亮前景，以距离变换的高值连通区为种子，在 BGR 上分水岭。红线含图像外边框。限 100 万像素。",
    BGR,
    level,
    num(
        "fraction",
        "种子阈值 %",
        60,
        5,
        95,
        "相对全图最大内部距离。过低会合并种子，过高会丢失较小对象。",
    ),
    choice(
        "output",
        "显示",
        "区域着色",
        ["区域着色", "原图叠线"],
        "着色图背景为黑；原图叠线保留输入颜色。",
    ),
)
def watershed(a, level, fraction, output):
    g = gray(a)
    if g.size > 1_000_000:
        raise ValueError("分水岭请先缩至 100 万像素内")
    mask = cv2.threshold(g, level, 255, cv2.THRESH_BINARY)[1]
    if mask.all() or not mask.any() or min(g.shape) < 3:
        raise ValueError("分水岭需要前景和背景，且短边至少为 3")
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    seeds = (dist > dist.max() * fraction / 100).astype(np.uint8)
    n, markers = cv2.connectedComponentsWithAlgorithm(
        seeds, 8, cv2.CV_32S, cv2.CCL_SAUF
    )
    markers += 1
    markers[(mask != 0) & (seeds == 0)] = 0
    color = bgr(a)
    cv2.watershed(color, markers)
    if output == "区域着色":
        colors = np.random.default_rng(36).integers(45, 245, (n + 1, 3), dtype=np.uint8)
        colors[1] = 0
        color = colors[markers]
    color[markers == -1] = (40, 40, 255)
    return color


@op(
    FEAT,
    "LSD 亚像素线段",
    "createLineSegmentDetector",
    "imgproc__feature",
    "直接在灰度梯度区域拟合线段，以亚像素端点检测后取整绘制，无需先做 Canny。报告绘制线段的原始端点、长度和方向。限 100 万像素。",
    BGR,
    num("length", "最短长度 px", 28, 2, 500, "按原始端点间欧氏距离过滤。"),
    num(
        "angle",
        "角度容差 °",
        22.5,
        5.0,
        45.0,
        "允许归为同一支撑区域的梯度方向偏差。",
        0.5,
    ),
    num("count", "最多显示", 150, 1, 500, "较长线段优先显示。"),
)
def lsd(a, length, angle, count):
    g = gray(a)
    if g.size > 1_000_000 or min(g.shape) < 8:
        raise ValueError("LSD 要求短边至少 8，最多 100 万像素")
    detector = cv2.createLineSegmentDetector(
        cv2.LSD_REFINE_STD, 0.8, 0.6, 2.0, float(angle)
    )
    found = detector.detect(g)[0]
    out = bgr(a)
    records = []
    detected = retained = 0
    if found is not None:
        lines = found.reshape(-1, 4)
        lengths = np.linalg.norm(lines[:, :2] - lines[:, 2:], axis=1)
        detected = len(lines)
        retained = int(np.count_nonzero(lengths >= length))
        for index in np.argsort(-lengths)[:count]:
            if lengths[index] < length:
                break
            x, y, u, v = np.rint(lines[index]).astype(int)
            cv2.line(out, (x, y), (u, v), (190, 55, 255), 2, cv2.LINE_AA)
            records.append(segment_record(lines[index], (x, y, u, v)))
    return out, {
        "input_wh": [a.shape[1], a.shape[0]],
        "coordinate_system": "pixel_centers_xy_right_down",
        "orientation_convention": "clockwise_from_positive_x_mod_180",
        "detected_count": detected,
        "retained_count": retained,
        "filtered_count": detected - retained,
        "drawn_count": len(records),
        "detail_limit": count,
        "truncated": retained > count,
        "segments": records,
    }
