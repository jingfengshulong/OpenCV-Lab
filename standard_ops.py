"""每个函数只依赖 runtime 和显式参数，便于提取为独立脚本。"""

import cv2
import numpy as np

from runtime import bgr, bounds, gray, roi, stretch

DOCS = {
    "photo__inpaint": "d7/d8b",
    "photo__render": "df/dac",
    "calib3d": "d9/d0c",
    "photo__denoise": "d1/d79",
    "core__cluster": "d5/d38",
    "imgproc__filter": "d4/d86",
    "imgproc__transform": "da/d54",
    "imgproc__misc": "d7/d1b",
    "imgproc__draw": "d6/d6e",
    "imgproc__color__conversions": "d8/d01",
    "imgproc__colormap": "d3/d50",
    "imgproc__subdiv2d": "df/d5b",
    "imgproc__hist": "d6/dc7",
    "imgproc__shape": "d3/dc0",
    "imgproc__motion": "d7/df3",
    "imgproc__feature": "dd/d1a",
    "imgproc__object": "df/dfb",
    "imgproc__segmentation": "d3/d47",
    "imgproc__hal": "d3/df3",
    "core__array": "d2/de8",
    "video__track": "dc/d6b",
    "features2d": "da/d9b",
    "objdetect": "d5/d54",
}
OPS = {}
FUNCS = {}
COLOR = "颜色与亮度"
FILTER = "滤波与增强"
EDGE = "边缘与阈值"
MORPH = "形态学"
GEO = "几何变换"
FEAT = "特征与轮廓"
SAME = "同输入"
GRAY = "灰度"
MASK = "二值"
BGR = "BGR"


def num(key, label, default, lo, hi, hint, step=1):
    return {
        "key": key,
        "label": label,
        "default": default,
        "min": lo,
        "max": hi,
        "step": step,
        "hint": hint,
    }


def choice(key, label, default, values, hint):
    return {
        "key": key,
        "label": label,
        "default": default,
        "options": values,
        "hint": hint,
    }


def op(
    cat,
    title,
    fn,
    group,
    desc,
    out,
    *params,
    source="灰度或 BGR",
    editor=None,
    external=False,
):
    def register(func):
        key = func.__name__
        assert key not in OPS
        OPS[key] = {
            "id": key,
            "cat": cat,
            "title": title,
            "fn": "cv2." + fn,
            "doc": f"https://docs.opencv.org/4.13.0/{DOCS[group]}/group__{group}.html",
            "desc": desc,
            "source": source,
            "editor": editor,
            "external": external,
            "out": out,
            "params": params,
        }
        FUNCS[key] = func
        return func

    return register


def kernel(d=5, m=31):
    return num("k", "核尺寸", d, 3, m, "奇数边长，越大覆盖的邻域越宽。", 2)


@op(
    COLOR,
    "灰度化",
    "cvtColor",
    "imgproc__color__conversions",
    "按亮度权重合并 BGR 三通道，灰度输入直接保留。",
    GRAY,
)
def grayscale(a):
    return gray(a)


@op(
    FILTER,
    "高斯模糊",
    "GaussianBlur",
    "imgproc__filter",
    "用高斯加权平均抑制细小纹理与噪声。",
    SAME,
    kernel(9, 51),
    num("sigma", "标准差 σ", 2.0, 0, 20, "越大越平滑，0 表示根据核尺寸估算。", 0.1),
)
def gaussian(a, k, sigma):
    return cv2.GaussianBlur(a, (k, k), sigma)


@op(
    EDGE,
    "Canny 边缘",
    "Canny",
    "imgproc__feature",
    "转灰度后以双阈值连接边缘，适合提取形状。",
    MASK,
    num("low", "低阈值", 55, 0, 500, "剔除低于该梯度的弱响应。"),
    num("high", "高阈值", 145, 0, 500, "高于此值视为强边缘，须大于低阈值。"),
    choice(
        "norm", "梯度范数", "L2", ["L1", "L2"], "L2 使用欧氏长度，L1 使用绝对值之和。"
    ),
)
def canny(a, low, high, norm):
    if high <= low:
        raise ValueError("高阈值须大于低阈值")
    return cv2.Canny(gray(a), low, high, L2gradient=norm == "L2")


level = num("level", "灰度阈值", 127, 0, 255, "灰度大于阈值的像素判为前景。")


@op(
    EDGE,
    "全局阈值",
    "threshold",
    "imgproc__misc",
    "转灰度后用统一阈值分离前景和背景。",
    MASK,
    level,
    choice("invert", "前景", "亮", ["亮", "暗"], "暗前景会反转二值结果。"),
)
def binary(a, level, invert):
    return cv2.threshold(
        gray(a),
        level,
        255,
        cv2.THRESH_BINARY_INV if invert == "暗" else cv2.THRESH_BINARY,
    )[1]


def morph_element(shape, k):
    if isinstance(shape, list):
        return np.array([list(row) for row in shape], dtype=np.uint8)
    if shape in ("水平线", "垂直线"):
        line = np.zeros((k, k), dtype=np.uint8)
        line[k // 2, :] = 1
        return line if shape == "水平线" else line.T.copy()
    if shape in ("主对角线", "副对角线"):
        line = np.eye(k, dtype=np.uint8)
        return line if shape == "主对角线" else np.fliplr(line).copy()
    codes = {
        "矩形": cv2.MORPH_RECT,
        "十字": cv2.MORPH_CROSS,
        "椭圆": cv2.MORPH_ELLIPSE,
        "菱形": cv2.MORPH_DIAMOND,
    }
    return cv2.getStructuringElement(codes[shape], (k, k))


def morph_options():
    size = kernel(5, 21)
    shape = choice(
        "shape",
        "结构元素",
        "椭圆",
        ["矩形", "十字", "椭圆", "菱形", "水平线", "垂直线", "主对角线", "副对角线"],
        "点击网格自定义参与比较的位置。中心为锚点，非对称核可能使图形偏移。",
    )
    # 预览与运算共用 OpenCV 的离散形状，尤其是不同尺寸的椭圆。
    shape["elements"] = {
        name: {
            k: ["".join(map(str, row)) for row in morph_element(name, k)]
            for k in range(size["min"], size["max"] + 1, size["step"])
        }
        for name in shape["options"]
    }
    return shape, size


@op(
    MORPH,
    "形态学运算",
    "morphologyEx",
    "imgproc__filter",
    "各通道独立运算。用水平线和垂直线做开运算，比较不同方向的细节。支持自定义形态学核。",
    SAME,
    choice(
        "mode",
        "运算",
        "闭运算",
        ["腐蚀", "膨胀", "开运算", "闭运算", "梯度", "顶帽", "黑帽"],
        "腐蚀收缩亮区，膨胀扩展亮区，梯度突出边界。",
    ),
    *morph_options(),
    num("n", "迭代次数", 1, 1, 4, "每个基本腐蚀或膨胀操作的重复次数。"),
)
def morphology(a, mode, shape, k, n):
    modes = {
        "腐蚀": cv2.MORPH_ERODE,
        "膨胀": cv2.MORPH_DILATE,
        "开运算": cv2.MORPH_OPEN,
        "闭运算": cv2.MORPH_CLOSE,
        "梯度": cv2.MORPH_GRADIENT,
        "顶帽": cv2.MORPH_TOPHAT,
        "黑帽": cv2.MORPH_BLACKHAT,
    }
    element = morph_element(shape, k)
    return cv2.morphologyEx(a, modes[mode], element, iterations=n)


@op(
    GEO,
    "中心旋转",
    "warpAffine",
    "imgproc__transform",
    "绕像素中心坐标 (w−1)/2,(h−1)/2 旋转与等比缩放，保留画布大小，超出目标画布的内容裁掉。可选择插值和输入采样超界方式；二值/标签掩模建议最近邻。报告 OpenCV 的源→目标仿射矩阵。",
    SAME,
    num("angle", "角度 °", 15, -180, 180, "正值逆时针，负值顺时针。"),
    num(
        "scale",
        "缩放倍率",
        1.0,
        0.1,
        3,
        "小于 1 缩小，大于 1 放大，画布尺寸不变。",
        0.05,
    ),
    choice(
        "interp",
        "插值",
        "线性",
        ["最近邻", "线性", "三次", "Lanczos"],
        "最近邻保留离散标签；其余插值可能在边缘产生中间灰度。",
    ),
    choice(
        "edge",
        "超界像素",
        "填黑",
        ["填黑", "复制", "镜像", "循环"],
        "镜像为 BORDER_REFLECT_101，循环为 BORDER_WRAP；延拓不扩大画布。",
    ),
)
def rotate(a, angle, scale, interp, edge):
    h, w = a.shape[:2]
    bounds(w, h)
    center = ((w - 1) / 2, (h - 1) / 2)
    mat = cv2.getRotationMatrix2D(center, angle, scale)
    methods = {
        "最近邻": (cv2.INTER_NEAREST, "INTER_NEAREST"),
        "线性": (cv2.INTER_LINEAR, "INTER_LINEAR"),
        "三次": (cv2.INTER_CUBIC, "INTER_CUBIC"),
        "Lanczos": (cv2.INTER_LANCZOS4, "INTER_LANCZOS4"),
    }
    borders = {
        "填黑": (cv2.BORDER_CONSTANT, "BORDER_CONSTANT"),
        "复制": (cv2.BORDER_REPLICATE, "BORDER_REPLICATE"),
        "镜像": (cv2.BORDER_REFLECT_101, "BORDER_REFLECT_101"),
        "循环": (cv2.BORDER_WRAP, "BORDER_WRAP"),
    }
    flag, method = methods[interp]
    border, border_name = borders[edge]
    out = cv2.warpAffine(a, mat, (w, h), flags=flag, borderMode=border, borderValue=0)
    return out, dict(
        input_wh=[w, h],
        output_wh=[w, h],
        center_xy=list(center),
        source_to_output_2x3=mat.tolist(),
        interpolation=method,
        border_type=border_name,
        border_value=0 if border == cv2.BORDER_CONSTANT else None,
        coordinate_system="pixel_centers_xy_right_down",
    )


@op(
    FEAT,
    "Shi-Tomasi 角点",
    "goodFeaturesToTrack",
    "imgproc__feature",
    "在灰度图上检测角点，可用 cornerSubPix 细化位置；粉圈画在最终坐标的最近整数像素上。",
    BGR,
    num("count", "最多角点", 120, 1, 800, "最多保留的高响应点数。"),
    num("quality", "质量系数", 0.03, 0.01, 1, "相对于最强角点的最低响应比例。", 0.01),
    num("distance", "最小间距", 12, 1, 100, "相邻角点至少相隔的像素数。"),
    choice(
        "refine",
        "定位方式",
        "整像素",
        ["整像素", "亚像素"],
        "亚像素按局部灰度梯度迭代，不保证更准确。",
    ),
    num("radius", "搜索半径 (px)", 5, 1, 15, "仅用于亚像素；窗口边长为 2 × 半径 + 1。"),
    num(
        "iterations",
        "最大迭代次数",
        30,
        1,
        80,
        "仅用于亚像素；达到次数或移动量阈值即停止。",
    ),
    num(
        "epsilon",
        "停止位移 (px)",
        0.01,
        0.001,
        0.1,
        "仅用于亚像素；相邻迭代移动不超过此值即停止。",
        0.001,
    ),
)
def corners(
    a, count, quality, distance, refine="整像素", radius=5, iterations=30, epsilon=0.01
):
    result = bgr(a)
    mono = gray(a)
    h, w = mono.shape
    points = cv2.goodFeaturesToTrack(mono, count, quality, distance)
    seeds = (
        points.reshape(-1, 2) if points is not None else np.empty((0, 2), np.float32)
    )
    final = seeds.copy()
    accepted = np.zeros(len(seeds), dtype=bool)
    if refine == "亚像素" and len(seeds) and min(w, h) >= 2 * radius + 5:
        # The patch gradient needs one more pixel beyond its half window.
        margin = radius + 1
        upper = np.array([w - 1 - margin, h - 1 - margin])
        eligible = np.flatnonzero(np.all((seeds >= margin) & (seeds <= upper), axis=1))
        if len(eligible):
            refined = cv2.cornerSubPix(
                mono,
                seeds[eligible].copy(),
                (radius, radius),
                (-1, -1),
                (
                    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER,
                    iterations,
                    epsilon,
                ),
            ).reshape(-1, 2)
            valid = np.all((refined >= margin) & (refined <= upper), axis=1)
            accepted[eligible[valid]] = True
            final[eligible[valid]] = refined[valid]
    moves = np.linalg.norm(final.astype(np.float64) - seeds, axis=1)
    records = []
    for i, (x, y) in enumerate(final):
        cv2.circle(result, (round(x), round(y)), 5, (125, 30, 255), 2, cv2.LINE_AA)
        if i < 100:
            records.append(
                {
                    "initial_xy": seeds[i].tolist(),
                    "final_xy": final[i].tolist(),
                    "subpixel_used": bool(accepted[i]),
                    "shift_px": float(moves[i]),
                }
            )
    return result, {
        "input_wh": [w, h],
        "corner_count": len(seeds),
        "subpixel_count": int(accepted.sum()),
        "max_shift_px": float(moves.max()) if len(moves) else None,
        "corners": records,
    }


CORE = "core__array"
HIST = "imgproc__hist"
FILT = "imgproc__filter"
MISC = "imgproc__misc"
TRANS = "imgproc__transform"
SHAPE = "imgproc__shape"
SEG = "分割与测量"
CVT = "imgproc__color__conversions"


@op(
    COLOR,
    "颜色通道",
    "extractChannel",
    CORE,
    "把指定通道显示为灰度。HSV 色相 H 从 0–179 拉伸至 0–255。",
    GRAY,
    choice(
        "channel",
        "通道",
        "S",
        ["B", "G", "R", "H", "S", "V", "Lab-L", "Lab-a", "Lab-b"],
        "S 是饱和度，V 是明度。Lab 的 a、b 编码相对色度。",
    ),
)
def channel(a, channel):
    color = bgr(a)
    if channel in ("B", "G", "R"):
        return cv2.extractChannel(color, "BGR".index(channel))
    if channel.startswith("Lab"):
        return cv2.extractChannel(
            cv2.cvtColor(color, cv2.COLOR_BGR2Lab), "Lab".index(channel[-1])
        )
    plane = cv2.extractChannel(
        cv2.cvtColor(color, cv2.COLOR_BGR2HSV), "HSV".index(channel)
    )
    return cv2.convertScaleAbs(plane, alpha=255 / 179) if channel == "H" else plane


@op(
    COLOR,
    "HSV 选色",
    "inRange",
    CORE,
    "提取给定 HSV 范围。色相起点大于终点时跨过 179 回到 0，适合选红色。",
    MASK,
    num("h1", "色相起点", 170, 0, 179, "H 每单位约 2°。"),
    num("h2", "色相终点", 10, 0, 179, "包含端点。"),
    num("s", "最低饱和度", 100, 0, 255, "提高可排除灰白色。"),
    num("v", "最低明度", 65, 0, 255, "提高可排除暗部。"),
)
def hsv_mask(a, h1, h2, s, v):
    hsv = cv2.cvtColor(bgr(a), cv2.COLOR_BGR2HSV)
    if h1 <= h2:
        return cv2.inRange(hsv, (h1, s, v), (h2, 255, 255))
    return cv2.bitwise_or(
        cv2.inRange(hsv, (h1, s, v), (179, 255, 255)),
        cv2.inRange(hsv, (0, s, v), (h2, 255, 255)),
    )


@op(
    COLOR,
    "灰度直方图",
    "calcHist",
    HIST,
    "绘制 512×256 的灰度频数图，左暗右亮，高度按最大值缩放。后续步骤处理图表。",
    BGR,
    choice(
        "bins",
        "分箱数",
        "64",
        ["16", "32", "64", "128", "256"],
        "更多分箱显示更细的灰度分布。",
    ),
    choice("axis", "纵轴", "对数", ["线性", "对数"], "对数可突出低频灰度。"),
)
def histogram(a, bins, axis):
    n = int(bins)
    hist = cv2.calcHist([gray(a)], [0], None, [n], [0, 256]).ravel()
    if axis == "对数":
        hist = np.log1p(hist)
    chart = np.full((256, 512, 3), (48, 38, 22), np.uint8)
    step = 512 // n
    for i, v in enumerate(hist):
        h = round(236 * v / hist.max())
        if h:
            chart[244 - h : 244, i * step : (i + 1) * step - 1] = (188, 215, 85)
    chart[246:] = np.arange(512)[None, :, None] // 2
    return chart


@op(
    COLOR,
    "直方图均衡化",
    "equalizeHist",
    HIST,
    "转灰度后按累计分布重新映射亮度，增强全局对比。",
    GRAY,
)
def equalize(a):
    return cv2.equalizeHist(gray(a))


@op(
    COLOR,
    "局部均衡 CLAHE",
    "createCLAHE",
    HIST,
    "在灰度或 Lab 的 L 通道分块均衡，限制局部对比放大。",
    SAME,
    num("clip", "对比度限制", 2.0, 0.5, 12, "值越大，允许局部直方图峰值越高。", 0.5),
    num("tiles", "每轴分块数", 8, 2, 32, "分块越多，越关注小范围变化。"),
)
def clahe(a, clip, tiles):
    eq = cv2.createCLAHE(float(clip), (tiles, tiles))
    if a.ndim == 2:
        return eq.apply(a)
    lab = cv2.cvtColor(a, cv2.COLOR_BGR2Lab)
    lab[:, :, 0] = eq.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)


@op(
    COLOR,
    "伽马校正",
    "LUT",
    CORE,
    "按 255 × (通道值 / 255)^γ 映射。",
    SAME,
    num("gamma", "指数 γ", 0.65, 0.05, 4, "小于 1 提亮中间调，大于 1 压暗。", 0.05),
)
def gamma_curve(a, gamma):
    lut = np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)
    return cv2.LUT(a, lut)


@op(
    COLOR,
    "线性亮度与对比",
    "addWeighted",
    CORE,
    "输出为原值乘增益再加偏移，裁剪到 0–255。",
    SAME,
    num("gain", "增益", 1.2, 0, 3, "斜率控制对比度，过高会损失高光。", 0.05),
    num("offset", "偏移", 5, -255, 255, "正值提亮，负值压暗。"),
)
def contrast(a, gain, offset):
    return cv2.addWeighted(a, gain, a, 0, offset)


@op(
    COLOR,
    "反色",
    "bitwise_not",
    CORE,
    "每通道用 255 减原值，也可交换二值图前景与背景。",
    SAME,
)
def invert(a):
    return cv2.bitwise_not(a)


@op(
    COLOR,
    "伪彩映射",
    "applyColorMap",
    "imgproc__colormap",
    "以灰度查颜色表，适合观察距离或强度变化。",
    BGR,
    choice(
        "palette",
        "色表",
        "VIRIDIS",
        ["VIRIDIS", "TURBO", "INFERNO", "JET", "BONE"],
        "色表只改变灰度的显示颜色。",
    ),
)
def palette(a, palette):
    return cv2.applyColorMap(gray(a), getattr(cv2, "COLORMAP_" + palette))


@op(
    FILTER,
    "均值滤波",
    "blur",
    FILT,
    "邻域中每个像素等权，平滑同时会模糊边界。",
    SAME,
    kernel(7, 51),
)
def average(a, k):
    return cv2.blur(a, (k, k))


@op(
    FILTER,
    "中值滤波",
    "medianBlur",
    FILT,
    "以邻域中位数替代中心像素，常用于去椒盐噪声。",
    SAME,
    kernel(5, 21),
)
def median(a, k):
    return cv2.medianBlur(a, k)


@op(
    FILTER,
    "双边滤波",
    "bilateralFilter",
    FILT,
    "结合空间距离和像素差异加权，尽量保留边界。",
    SAME,
    kernel(7, 13),
    num("color", "颜色标准差", 55, 1, 200, "越大越容易混合颜色差异大的点。"),
    num("space", "空间标准差", 8, 1, 80, "越大越重视核内较远的点。"),
)
def bilateral(a, k, color, space):
    return cv2.bilateralFilter(a, k, color, space)


@op(
    FILTER,
    "反锐化掩模",
    "addWeighted",
    CORE,
    "将原图与高斯模糊图的差异加回原图以增强细节。",
    SAME,
    num("sigma", "模糊范围", 2.0, 0.5, 5, "提高会增强更宽的边缘。", 0.5),
    num("amount", "锐化强度", 1.2, 0, 4, "过大会产生光晕或放大噪声。", 0.1),
)
def sharpen(a, sigma, amount):
    smooth = cv2.GaussianBlur(a, (0, 0), sigma)
    return cv2.addWeighted(a, 1 + amount, smooth, -amount, 0)


axis = choice(
    "axis",
    "梯度方向",
    "幅值",
    ["水平 X", "垂直 Y", "幅值"],
    "X 突出竖直边缘，Y 突出水平边缘，幅值合并两方向。",
)
gain = num("gain", "响应增益", 1.0, 0.01, 3, "取绝对值并乘增益，超过 255 截断。", 0.01)


@op(
    EDGE,
    "Sobel 梯度",
    "Sobel",
    FILT,
    "对灰度求一阶导数，先保留浮点符号，再显示强度。",
    GRAY,
    axis,
    kernel(3, 7),
    gain,
)
def sobel(a, axis, k, gain):
    g = gray(a)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=k)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=k)
    v = dx if axis == "水平 X" else dy if axis == "垂直 Y" else cv2.magnitude(dx, dy)
    return cv2.convertScaleAbs(v, alpha=gain)


@op(
    EDGE,
    "Scharr 梯度",
    "Scharr",
    FILT,
    "使用固定 3×3 Scharr 核计算灰度梯度，原始响应较强。",
    GRAY,
    axis,
    num("gain", "响应增益", 0.2, 0.01, 2, "绝对值乘增益后饱和到 8 位。", 0.01),
)
def scharr(a, axis, gain):
    g = gray(a)
    x = cv2.Scharr(g, cv2.CV_32F, 1, 0)
    y = cv2.Scharr(g, cv2.CV_32F, 0, 1)
    v = x if axis == "水平 X" else y if axis == "垂直 Y" else cv2.magnitude(x, y)
    return cv2.convertScaleAbs(v, alpha=gain)


@op(
    EDGE,
    "拉普拉斯响应",
    "Laplacian",
    FILT,
    "显示灰度二阶导数之和的绝对值，对噪声也敏感。",
    GRAY,
    kernel(3, 7),
    gain,
)
def laplacian(a, k, gain):
    return cv2.convertScaleAbs(cv2.Laplacian(gray(a), cv2.CV_32F, ksize=k), alpha=gain)


@op(
    EDGE,
    "自适应阈值",
    "adaptiveThreshold",
    MISC,
    "以局部均值减常量为阈值，对光照不均的灰度图有用。",
    MASK,
    kernel(15, 101),
    num("bias", "减去常量 C", 4, -40, 40, "越大越容易判为白色。"),
    choice("method", "邻域权重", "高斯", ["均值", "高斯"], "高斯权重更关注中心。"),
)
def adaptive(a, k, bias, method):
    m = (
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C
        if method == "高斯"
        else cv2.ADAPTIVE_THRESH_MEAN_C
    )
    return cv2.adaptiveThreshold(gray(a), 255, m, cv2.THRESH_BINARY, k, bias)


def automatic_threshold(a, invert, method):
    if not a.size:
        raise ValueError("自动阈值需要至少一个输入像素。")
    bright = invert == "亮"
    polarity = cv2.THRESH_BINARY if bright else cv2.THRESH_BINARY_INV
    threshold, mask = cv2.threshold(gray(a), 0, 255, polarity | method)
    foreground = cv2.countNonZero(mask)
    return mask, {
        "threshold": int(threshold),
        "foreground_rule": ">" if bright else "<=",
        "foreground_pixels": foreground,
        "total_pixels": int(mask.size),
        "foreground_fraction": foreground / mask.size,
    }


@op(
    EDGE,
    "大津法 Otsu",
    "threshold",
    MISC,
    "在本步灰度直方图上寻找使类间方差最大的阈值，适合尝试分开两个灰度群。报告实际阈值及白色前景占比。",
    MASK,
    choice("invert", "前景", "亮", ["亮", "暗"], "暗前景会反转输出。"),
)
def otsu(a, invert):
    return automatic_threshold(a, invert, cv2.THRESH_OTSU)


@op(
    EDGE,
    "三角阈值 Triangle",
    "threshold",
    MISC,
    "用灰度直方图的峰到长尾端连线估计阈值，适合尝试单峰、偏斜的分布；不能保证分出目标。",
    MASK,
    choice(
        "invert",
        "前景",
        "亮",
        ["亮", "暗"],
        "亮前景取灰度 > 阈值，暗前景取灰度 ≤ 阈值。",
    ),
)
def triangle(a, invert):
    return automatic_threshold(a, invert, cv2.THRESH_TRIANGLE)


@op(
    MORPH,
    "距离变换",
    "distanceTransform",
    MISC,
    "计算前景像素中心到图内最近背景像素中心的距离；图外不作背景。灰度图按本图范围拉伸到 0–255，报告保留未拉伸的像素距离。",
    GRAY,
    level,
    choice(
        "metric",
        "距离",
        "L2",
        ["L1", "L2", "C", "L2 精确"],
        "L1 为曼哈顿，C 为棋盘距离；L2 保留 5×5 近似欧氏算法，L2 精确使用精确欧氏变换。",
    ),
)
def distance_map(a, level, metric):
    mask = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    count = int(np.count_nonzero(mask))
    if count == mask.size:
        raise ValueError(
            "图内没有背景像素，距离未定义。请提高灰度阈值或换用含背景的图片。"
        )
    norm = {"L1": cv2.DIST_L1, "C": cv2.DIST_C}.get(metric, cv2.DIST_L2)
    size = cv2.DIST_MASK_PRECISE if metric == "L2 精确" else 5
    raw = cv2.distanceTransform(mask, norm, size)
    # Background distances are zero. Sum without allocating a foreground-only copy.
    maximum = average = peak = None
    if count:
        y, x = np.unravel_index(np.argmax(raw), raw.shape)
        peak = [int(x), int(y)]
        # SIMD paths can differ below float32 precision; avoid spurious report digits.
        maximum = round(float(raw[y, x]), 6)
        average = round(float(raw.sum(dtype=np.float64) / count), 6)
    return stretch(raw), {
        "foreground_pixels": count,
        "background_pixels": int(mask.size) - count,
        "max_distance_px": maximum,
        "mean_distance_px": average,
        "peak_xy": peak,
    }


def rectangle(x, y, w, h):
    return [
        num("x", "左边界 %", x, 0, 99.9999, "相对于当前图像宽度，从左侧算起。", 0.0001),
        num("y", "上边界 %", y, 0, 99.9999, "相对于当前图像高度，从上方算起。", 0.0001),
        num(
            "width", "区域宽度 %", w, 0.0001, 100, "左边界加宽度不能超过 100。", 0.0001
        ),
        num(
            "height", "区域高度 %", h, 0.0001, 100, "上边界加高度不能超过 100。", 0.0001
        ),
    ]


@op(
    GEO,
    "裁剪 ROI",
    "getRectSubPix",
    TRANS,
    "按比例截取矩形区域。边界向下取整，最小为 1 像素。",
    SAME,
    *rectangle(55, 5, 30, 68),
    editor="roi",
)
def crop(a, x, y, width, height):
    x0, y0, x1, y1 = roi(a, x, y, width, height)
    return cv2.getRectSubPix(
        a, (x1 - x0, y1 - y0), ((x0 + x1 - 1) / 2, (y0 + y1 - 1) / 2)
    )


@op(
    GEO,
    "缩放尺寸",
    "resize",
    TRANS,
    "等比缩放并四舍五入尺寸，检查中间图像上限。",
    SAME,
    num("percent", "比例 %", 60, 5, 300, "100 保持尺寸，放大不能增加真实细节。"),
    choice(
        "interp",
        "插值",
        "区域",
        ["最近邻", "线性", "三次", "区域", "Lanczos"],
        "缩小推荐区域，标签和二值图建议最近邻。",
    ),
)
def resize(a, percent, interp):
    h, w = a.shape[:2]
    size = (max(1, round(w * percent / 100)), max(1, round(h * percent / 100)))
    bounds(*size)
    modes = {
        "最近邻": cv2.INTER_NEAREST,
        "线性": cv2.INTER_LINEAR,
        "三次": cv2.INTER_CUBIC,
        "区域": cv2.INTER_AREA,
        "Lanczos": cv2.INTER_LANCZOS4,
    }
    return cv2.resize(a, size, interpolation=modes[interp])


@op(
    GEO,
    "平移与错切",
    "warpAffine",
    TRANS,
    "横向错切以水平中线为基准，叠加两个方向的平移。画布大小不变。",
    SAME,
    num("tx", "水平平移 %", 5, -100, 100, "正数向右。"),
    num("ty", "垂直平移 %", 0, -100, 100, "正数向下。"),
    num(
        "shear", "水平错切", 0.2, -1, 1, "垂直每移动一个像素，水平偏移的像素数。", 0.01
    ),
)
def affine(a, tx, ty, shear):
    h, w = a.shape[:2]
    mat = np.float32(
        [[1, shear, w * tx / 100 - shear * (h - 1) / 2], [0, 1, h * ty / 100]]
    )
    return cv2.warpAffine(a, mat, (w, h))


@op(
    GEO,
    "四点透视",
    "warpPerspective",
    TRANS,
    "将四个源点按左上、右上、右下、左下顺序拉正至整个画布。须为顺时针凸四边形；可保留输入尺寸、按边长估计或指定输出宽高。",
    SAME,
    *[
        num(key, label, d, 0, 100, "按当前图像跨度的百分比定位，左上为原点。", 0.0001)
        for key, label, d in [
            ("x1", "左上 X %", 12),
            ("y1", "左上 Y %", 8),
            ("x2", "右上 X %", 87),
            ("y2", "右上 Y %", 8),
            ("x3", "右下 X %", 100),
            ("y3", "右下 Y %", 100),
            ("x4", "左下 X %", 0),
            ("y4", "左下 Y %", 100),
        ]
    ],
    choice(
        "canvas",
        "输出画布",
        "输入尺寸",
        ["输入尺寸", "按边长估计", "指定尺寸"],
        "边长估计分别选上/下、左/右边中较长的像素跨度，不能恢复物体的真实比例。",
    ),
    num(
        "out_w",
        "指定宽度 px",
        640,
        2,
        4096,
        "仅指定尺寸时生效；例如已知横向卡片宽高比，可填入同比例尺寸。",
    ),
    num(
        "out_h", "指定高度 px", 480, 2, 4096, "仅指定尺寸时生效；最多 4,194,304 像素。"
    ),
    choice(
        "interp",
        "插值",
        "线性",
        ["最近邻", "线性", "三次", "Lanczos"],
        "照片默认线性。二值掩模或类别标签请选最近邻，避免混出不存在的标签。",
    ),
    choice(
        "edge",
        "超界像素",
        "填黑",
        ["填黑", "复制"],
        "插值核采样到原图边界外时填 0，或复制最近的边缘像素；不改变四点与画布。",
    ),
    editor="quad",
)
def perspective(
    a,
    x1,
    y1,
    x2,
    y2,
    x3,
    y3,
    x4,
    y4,
    canvas="输入尺寸",
    out_w=640,
    out_h=480,
    interp="线性",
    edge="填黑",
):
    h, w = a.shape[:2]
    src = (
        np.float32([[x1, y1], [x2, y2], [x3, y3], [x4, y4]])
        * np.float32([w - 1, h - 1])
        / 100
    )
    if not cv2.isContourConvex(src) or cv2.contourArea(src, oriented=True) < 1:
        raise ValueError("请检查四个点的顺序、凸性与面积")
    if canvas == "指定尺寸":
        w, h = out_w, out_h
    elif canvas == "按边长估计":
        edges = np.roll(src.astype(np.float64), -1, axis=0) - src
        spans = np.hypot(edges[:, 0], edges[:, 1])
        # Distances are centre-to-centre: a 20-pixel wide strip spans 19 pixels.
        w = max(2, 1 + int(max(spans[0], spans[2]) + 0.5))
        h = max(2, 1 + int(max(spans[1], spans[3]) + 0.5))
    bounds(w, h)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    flags = {
        "最近邻": cv2.INTER_NEAREST,
        "线性": cv2.INTER_LINEAR,
        "三次": cv2.INTER_CUBIC,
        "Lanczos": cv2.INTER_LANCZOS4,
    }
    border = {"填黑": cv2.BORDER_CONSTANT, "复制": cv2.BORDER_REPLICATE}
    return cv2.warpPerspective(
        a,
        cv2.getPerspectiveTransform(src, dst),
        (w, h),
        flags=flags[interp],
        borderMode=border[edge],
        borderValue=0,
    )


@op(
    GEO,
    "镜像翻转",
    "flip",
    CORE,
    "沿水平或垂直方向翻转图像。",
    SAME,
    choice(
        "direction", "方向", "左右", ["左右", "上下", "双向"], "双向等效于旋转 180°。"
    ),
)
def flip(a, direction):
    return cv2.flip(a, {"左右": 1, "上下": 0, "双向": -1}[direction])


@op(
    GEO,
    "极坐标展开",
    "warpPolar",
    TRANS,
    "把圆周变化展开为纵向角度，横向为半径。以画面中心为极点。",
    SAME,
    num("radius", "半径 %", 50, 5, 100, "相对于较短边，超出原图部分填黑。"),
    choice(
        "mode", "径向尺度", "线性", ["线性", "对数"], "对数刻度更多地展示中心附近。"
    ),
)
def polar(a, radius, mode):
    h, w = a.shape[:2]
    r = min(w, h) * radius / 100
    if r <= 1:
        raise ValueError("展开半径须大于 1 像素")
    flag = cv2.WARP_POLAR_LOG if mode == "对数" else cv2.WARP_POLAR_LINEAR
    return cv2.warpPolar(
        a,
        (w, h),
        ((w - 1) / 2, (h - 1) / 2),
        r,
        flag | cv2.WARP_FILL_OUTLIERS | cv2.INTER_LINEAR,
    )


area = num("area", "最小面积", 80, 0, 20000, "过滤小区域，单位为平方像素。")


@op(
    FEAT,
    "外轮廓",
    "findContours",
    SHAPE,
    "在灰度阈值图上找最外层轮廓，按几何面积过滤后叠加。限 150 万像素。",
    BGR,
    level,
    area,
    choice(
        "style",
        "显示",
        "描边",
        ["描边", "外接框", "凸包", "最小外接矩形"],
        "凸包包住凹陷，最小外接矩形可倾斜。",
    ),
)
def contours(a, level, area, style):
    if a.shape[0] * a.shape[1] > 1500000:
        raise ValueError("轮廓输入超过 150 万像素，请先缩小")
    mask = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    curves, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = bgr(a)
    for c in curves:
        if cv2.contourArea(c) < area:
            continue
        if style == "外接框":
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (70, 25, 245), 2)
            continue
        if style == "凸包":
            c = cv2.convexHull(c)
        if style == "最小外接矩形":
            c = np.int32(cv2.boxPoints(cv2.minAreaRect(c)))
        cv2.drawContours(out, [c], -1, (70, 25, 245), 2)
    return out


@op(
    FEAT,
    "ORB 关键点",
    "ORB_create",
    "features2d",
    "检测多尺度关键点，蓝色圆环表示尺度，短线表示方向。报告按响应列出最多 100 个点，不计算描述子。",
    BGR,
    num("count", "关键点目标数", 250, 10, 1500, "控制保留的关键点数量。"),
    num("threshold", "FAST 阈值", 18, 1, 100, "越低越容易检出弱角点。"),
    num("levels", "金字塔层数", 6, 1, 10, "更多层可处理更多尺度。"),
)
def orb(a, count, threshold, levels):
    if min(a.shape[:2]) < 32:
        raise ValueError("ORB 要求短边至少 32 像素")
    detector = cv2.ORB_create(nfeatures=count, nlevels=levels, fastThreshold=threshold)
    kp = detector.detect(gray(a), None)
    view = cv2.drawKeypoints(
        bgr(a),
        kp,
        None,
        color=(255, 94, 30),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )

    # Only the report is ranked: keep detector order for the original overlay.
    ranked = sorted(kp, key=lambda p: -p.response)[:100]
    return view, dict(
        size=[a.shape[1], a.shape[0]],
        detected_count=len(kp),
        count=len(kp),
        fields=["x", "y", "size_px", "angle_deg", "response", "octave_raw"],
        points=[
            [*p.pt, p.size, None if p.angle == -1 else p.angle, p.response, p.octave]
            for p in ranked
        ],
    )


@op(
    FEAT,
    "Harris 响应",
    "cornerHarris",
    "imgproc__feature",
    "计算灰度角点响应，负值截零，正值归一化到 0–255。",
    GRAY,
    num("block", "邻域边长", 3, 2, 15, "越大则聚合更宽范围的梯度。"),
    num("sensitivity", "常量 k", 0.04, 0.01, 0.15, "越大越抑制沿边缘的响应。", 0.01),
)
def harris(a, block, sensitivity):
    response = cv2.cornerHarris(gray(a), block, 3, sensitivity)
    return stretch(np.maximum(response, 0))


def segment_record(raw, drawn):
    """Pixel-centre geometry for exactly one segment passed to cv2.line."""
    import math

    x, y, u, v = map(float, raw)
    dx, dy = u - x, v - y
    length = math.hypot(dx, dy)
    return {
        "start_xy": [x, y],
        "end_xy": [u, v],
        "length_px": length,
        "orientation_deg": math.degrees(math.atan2(dy, dx)) % 180 if length else None,
        "drawn_start_xy": [int(drawn[0]), int(drawn[1])],
        "drawn_end_xy": [int(drawn[2]), int(drawn[3])],
    }


@op(
    FEAT,
    "线段检测",
    "HoughLinesP",
    "imgproc__feature",
    "灰度图经 Canny (50, 150) 后用概率霍夫变换检测，最多显示并报告 500 条的端点、长度和方向。限 150 万像素。",
    BGR,
    num("votes", "投票阈值", 50, 5, 300, "直线得到足够像素支持才入选。"),
    num("length", "最短长度", 40, 1, 500, "以像素计。"),
    num("gap", "最大断点间距", 8, 0, 100, "同一直线上可连接的空隙长度。"),
)
def lines(a, votes, length, gap):
    if a.shape[0] * a.shape[1] > 1500000:
        raise ValueError("线段检测请先缩至 150 万像素内")
    edges = cv2.Canny(gray(a), 50, 150)
    if cv2.countNonZero(edges) > 150000:
        raise ValueError("边缘过密，请先平滑或缩小图像")
    found = cv2.HoughLinesP(
        edges, 1, np.pi / 180, votes, minLineLength=length, maxLineGap=gap
    )
    out = bgr(a)
    records = []
    detected = 0 if found is None else len(found)
    limit = 500
    if found is not None:
        for x, y, u, v in found[:limit, 0]:
            cv2.line(out, (x, y), (u, v), (15, 45, 255), 2, cv2.LINE_AA)
            records.append(segment_record((x, y, u, v), (x, y, u, v)))
    return out, {
        "input_wh": [a.shape[1], a.shape[0]],
        "coordinate_system": "pixel_centers_xy_right_down",
        "orientation_convention": "clockwise_from_positive_x_mod_180",
        "detected_count": detected,
        "retained_count": detected,
        "drawn_count": len(records),
        "detail_limit": limit,
        "truncated": detected > limit,
        "segments": records,
    }


def clip_polar_line(rho, theta, w, h):
    """Intersect the infinite line with the closed pixel-centre rectangle."""
    import math

    c, s = math.cos(theta), math.sin(theta)
    point, direction = (rho * c, rho * s), (-s, c)
    lower, upper = -math.inf, math.inf
    for p, v, last in zip(point, direction, (w - 1, h - 1)):
        if abs(v) < 1e-12:
            if not 0 <= p <= last:
                return None
            continue
        a, b = sorted((-p / v, (last - p) / v))
        lower, upper = max(lower, a), min(upper, b)
        if lower > upper:
            return None

    def endpoint(t):
        return [
            min(last, max(0, round(p + t * v)))
            for p, v, last in zip(point, direction, (w - 1, h - 1))
        ]

    return [endpoint(lower), endpoint(upper)]


@op(
    FEAT,
    "标准霍夫直线",
    "HoughLines",
    "imgproc__feature",
    "灰度图经 Canny (50, 150) 后在极坐标累加器中检出直线，以 ρ（带符号距离）和 θ（法线角）表示，延伸至图内边界，不是有限线段。限 150 万像素。",
    BGR,
    num("rho_step", "距离分辨率 px", 1, 1, 8, "极坐标 ρ 方向的分箱宽度。"),
    num(
        "theta_step",
        "角度分辨率 °",
        1,
        1,
        15,
        "法线角 θ 在 0–180° 内分箱，内部换算为弧度。",
    ),
    num(
        "votes", "投票阈值", 70, 5, 2000, "累加器阈值，越高通常越少检出；不等于置信度。"
    ),
    num(
        "maximum",
        "查看峰值上限",
        50,
        1,
        300,
        "按 OpenCV 返回顺序最多检查及绘制的直线峰值。",
    ),
)
def polar_lines(a, rho_step, theta_step, votes, maximum):
    import math

    h, w = a.shape[:2]
    if h * w > 1_500_000:
        raise ValueError("标准霍夫直线请先缩至 150 万像素内")
    # Bound the accumulator including padding/rounding in OpenCV's bin count.
    angle_bins = math.ceil(180 / theta_step) + 3
    rho_bins = math.ceil((2 * (w + h) + 1) / rho_step) + 3
    if rho_bins * angle_bins > 2_000_000:
        raise ValueError("极坐标累加器过大，请增大距离或角度分辨率，或缩小输入")
    edges = cv2.Canny(gray(a), 50, 150)
    if cv2.countNonZero(edges) > 150_000:
        raise ValueError("边缘过密，请先平滑或缩小图像")
    found = cv2.HoughLines(edges, rho_step, math.radians(theta_step), votes)
    out = bgr(a)
    detected = 0 if found is None else len(found)
    records = []
    drawn_count = 0
    if found is not None:
        for rho, theta in found[:maximum, 0]:
            rho, theta = float(rho), float(theta)
            clipped = clip_polar_line(rho, theta, w, h)
            if clipped is not None:
                cv2.line(
                    out,
                    tuple(clipped[0]),
                    tuple(clipped[1]),
                    (15, 45, 255),
                    2,
                    cv2.LINE_AA,
                )
                drawn_count += 1
            records.append(
                {
                    "rho_px": rho,
                    "normal_angle_rad": theta,
                    "normal_angle_deg": math.degrees(theta),
                    "drawn_start_xy": None if clipped is None else clipped[0],
                    "drawn_end_xy": None if clipped is None else clipped[1],
                }
            )
    return out, {
        "input_wh": [w, h],
        "coordinate_system": "pixel_centers_xy_right_down",
        "normal_angle_convention": "clockwise_from_positive_x_0_to_pi_rad",
        "detected_count": detected,
        "examined_count": len(records),
        "drawn_count": drawn_count,
        "detail_limit": maximum,
        "truncated": detected > maximum,
        "polar_lines": records,
    }


def template_peak(scores, patch, scope, exclude=None, method="TM_CCOEFF_NORMED"):
    """Summarize valid top-lefts; the excluded view is never used for a heatmap."""
    rows, cols = scores.shape
    h, w = patch.shape
    count = scores.size
    if exclude is not None:
        x0, y0, x1, y1 = exclude
        overlaps = scores[max(0, y0 - h + 1) : y1, max(0, x0 - w + 1) : x1]
        count -= overlaps.size
        if not count:
            raise ValueError("没有非重叠候选，请缩小模板")
        overlaps[:] = -2
    lo, hi, low_xy, high_xy = cv2.minMaxLoc(scores)
    distance = method == "TM_SQDIFF_NORMED"
    (x, y), raw = (low_xy, lo) if distance else (high_xy, hi)
    result = dict(
        method=method,
        search_scope=scope,
        best_score=1.0 - raw if distance else raw,
        best_xy=[x, y],
        template_size=[w, h],
        score_map_size=[cols, rows],
        candidate_count=count,
    )
    if scope == "external":
        result.update(raw_score=raw, score_transform="1 - raw" if distance else "raw")
    return result


@op(
    FEAT,
    "同图模板匹配",
    "matchTemplate",
    "imgproc__object",
    "从当前灰度图裁出模板。热图及其最高分包含原模板自身；查重仅在不重叠的位置找最高分。报告列出实际像素尺寸、候选数和最佳左上角。",
    BGR,
    choice(
        "view",
        "结果",
        "相关热图",
        ["相关热图", "查找重复"],
        "热图尺寸为原宽高减模板宽高再加 1。查重用青框标模板，红框标最佳非重叠候选。",
    ),
    *rectangle(63, 16, 10, 12),
    editor="roi",
)
def template(a, view, x, y, width, height):
    x0, y0, x1, y1 = roi(a, x, y, width, height)
    g = gray(a)
    patch = g[y0:y1, x0:x1]
    if patch.min() == patch.max():
        raise ValueError("模板为纯色，请选择含纹理的区域")
    scores = cv2.matchTemplate(g, patch, cv2.TM_CCOEFF_NORMED)
    heatmap = view == "相关热图"
    box = (x0, y0, x1, y1)
    report = template_peak(
        scores,
        patch,
        "including_source" if heatmap else "nonoverlap",
        None if heatmap else box,
    )
    report["source_xy"] = [x0, y0]
    if heatmap:
        return cv2.applyColorMap(
            np.rint((scores + 1) * 127.5).clip(0, 255).astype(np.uint8),
            cv2.COLORMAP_TURBO,
        ), report
    h, w = patch.shape
    u, v = report["best_xy"]
    score = report["best_score"]
    out = bgr(a)
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (235, 232, 0), 2)
    cv2.rectangle(out, (u, v), (u + w - 1, v + h - 1), (22, 20, 255), 2)
    cv2.putText(
        out,
        f"{score:.3f}",
        (u, max(16, v - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (22, 20, 255),
        2,
    )
    return out, report


@op(
    SEG,
    "连通域着色",
    "connectedComponentsWithStatsWithAlgorithm",
    SHAPE,
    "对亮前景按标签着色，黑色表示背景或被过滤的区域。统计全部保留区域，按面积列出最大的 50 个区域（同面积按标签）。上限 150 万像素。",
    BGR,
    level,
    area,
    choice("connect", "连通性", "8", ["4", "8"], "4 只连接上下左右，8 也连接对角。"),
)
def components(a, level, area, connect):
    if a.shape[0] * a.shape[1] > 1500000:
        raise ValueError("连通域请先缩至 150 万像素内")
    mask = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    count, labels, stats, centers = cv2.connectedComponentsWithStatsWithAlgorithm(
        mask, int(connect), cv2.CV_32S, cv2.CCL_SAUF
    )
    colors = np.random.default_rng(42).integers(48, 256, (count, 3), dtype=np.uint8)
    colors[stats[:, cv2.CC_STAT_AREA] < area] = 0
    colors[0] = 0
    # Label zero is background, even when the input is entirely foreground.
    sizes = stats[1:, cv2.CC_STAT_AREA]
    kept = np.flatnonzero(sizes >= area) + 1
    pixels = sizes[kept - 1]
    limit = 50
    # Avoid sorting every label for tiny, disconnected noise regions.
    if kept.size > limit:
        cutoff = np.partition(pixels, pixels.size - limit)[-limit]
        larger = kept[pixels > cutoff]
        top = np.concatenate((larger, kept[pixels == cutoff][: limit - larger.size]))
    else:
        top = kept
    top = top[np.lexsort((top, -sizes[top - 1]))]
    return colors[labels], {
        "foreground_pixels": int(sizes.sum()),
        "retained_pixels": int(pixels.sum()),
        "retained_count": int(kept.size),
        "detail_limit": limit,
        "truncated": bool(kept.size > limit),
        "components": [
            {
                "label": int(i),
                "pixels": int(sizes[i - 1]),
                "bbox_xywh": stats[i, :4].tolist(),
                "centroid_xy": centers[i].tolist(),
                "color_bgr": colors[i].tolist(),
            }
            for i in top
        ],
    }


@op(
    SEG,
    "种子漫水填充",
    "floodFill",
    MISC,
    "从指定种子提取连通区域，输出原尺寸 0/255 掩模。对灰度或 BGR 各通道使用对称容差；固定范围与种子比较，浮动范围与已连通邻点比较，可能沿缓慢变化的渐变扩散。报告原生填充面积和像素包围框，不代表语义主体。",
    MASK,
    num("x", "种子 X %", 34, 0, 100, "0 为左端，100 为右端；映射到最近像素中心。"),
    num("y", "种子 Y %", 38, 0, 100, "0 为顶端，100 为底端；映射到最近像素中心。"),
    num(
        "diff",
        "对称颜色容差",
        18,
        0,
        255,
        "各通道上下容差均为该值（loDiff = upDiff）。",
    ),
    choice("connect", "连通性", "4", ["4", "8"], "4 仅上下左右，8 允许对角。"),
    choice(
        "range_mode",
        "比较范围",
        "固定范围",
        ["固定范围", "浮动范围"],
        "固定范围逐像素与种子比较；浮动范围与已连通的相邻像素比较。",
    ),
)
def flood(a, x, y, diff, connect, range_mode):
    h, w = a.shape[:2]
    bounds(w, h)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    seed = (round((w - 1) * x / 100), round((h - 1) * y / 100))
    flags = int(connect) | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    if range_mode == "固定范围":
        flags |= cv2.FLOODFILL_FIXED_RANGE
    count, _, _, rect = cv2.floodFill(
        a.copy(), mask, seed, 0, (diff,) * 3, (diff,) * 3, flags
    )
    return mask[1:-1, 1:-1].copy(), dict(
        input_wh=[w, h],
        seed_xy=list(seed),
        seed_values=np.asarray(a[seed[1], seed[0]]).reshape(-1).tolist(),
        seed_channels="gray" if a.ndim == 2 else "BGR",
        connectivity=int(connect),
        range_mode=range_mode,
        filled_pixels=int(count),
        filled_fraction=float(count / (w * h)),
        bbox_xywh=list(rect),
    )


@op(
    SEG,
    "颜色聚类",
    "kmeans",
    "core__cluster",
    "按 BGR 颜色分组，以聚类中心重绘。固定随机种子，最多 30 万像素拟合，再分块分类。",
    BGR,
    num("clusters", "颜色簇数", 6, 2, 16, "目标颜色数量，颜色单一时簇中心可重复。"),
)
def quantize(a, clusters):
    pixels = bgr(a).reshape(-1, 3)
    if len(pixels) < clusters:
        raise ValueError("像素数不足以聚类")
    train = pixels[:: max(1, (len(pixels) + 299999) // 300000)].astype(np.float32)
    cv2.setRNGSeed(17)
    _, _, centers = cv2.kmeans(
        train,
        clusters,
        None,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 12, 0.5),
        1,
        cv2.KMEANS_PP_CENTERS,
    )
    out = np.empty_like(pixels)
    for start in range(0, len(pixels), 65536):
        block = pixels[start : start + 65536].astype(np.float32)
        _, idx = cv2.batchDistance(
            block, centers, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1
        )
        out[start : start + len(block)] = np.rint(centers[idx.ravel()])
    return out.reshape(*a.shape[:2], 3)


@op(
    FEAT,
    "外部模板匹配",
    "matchTemplate",
    "imgproc__object",
    "上传带纹理模板，按灰度搜索同尺度图案。三种方法统一为分数越高越相似（非概率）；红框只标出达标的最佳位置。",
    BGR,
    choice(
        "ref",
        "模板引用",
        "template.png",
        ["template.png"],
        "所有外部匹配步骤共用这张模板。导出时传 --template 指定它。",
    ),
    choice(
        "view",
        "输出",
        "最佳位置",
        ["最佳位置", "相关热图"],
        "热图坐标表示模板左上角；相关系数按 −1～1，另两种按 0～1 着色，均为高分更相似。",
    ),
    num(
        "minimum",
        "最低匹配分数",
        0.75,
        -1,
        1,
        "分数大于等于阈值即达标，影响红框，不改变热图。",
        0.01,
    ),
    choice(
        "method",
        "匹配方法",
        "TM_CCOEFF_NORMED",
        ["TM_CCOEFF_NORMED", "TM_CCORR_NORMED", "TM_SQDIFF_NORMED"],
        "CCOEFF 为去均值相关；CCORR 不去均值；SQDIFF 比较归一化平方差，显示分数为 1 − 原始距离。",
    ),
    source="当前图 + 模板",
    external=True,
)
def external_match(
    a, ref, view, minimum, method="TM_CCOEFF_NORMED", *, template_image=None
):
    if template_image is None:
        raise ValueError(f"请重新导入外部模板 {ref}，脚本需 --template 参数")
    g = gray(a)
    patch = gray(template_image)
    h, w = patch.shape
    if h > g.shape[0] or w > g.shape[1]:
        raise ValueError("模板不能比本步输入更宽或更高")
    if patch.min() == patch.max():
        raise ValueError("模板转灰度后为纯色，请使用带纹理模板")
    methods = {
        "TM_CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
        "TM_CCORR_NORMED": cv2.TM_CCORR_NORMED,
        "TM_SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
    }
    if method not in methods:
        raise ValueError("未知模板匹配方法")
    scores = cv2.matchTemplate(g, patch, methods[method])
    report = template_peak(scores, patch, "external", method=method)
    x, y = report["best_xy"]
    score = report["best_score"]
    report["threshold_passed"] = score >= minimum
    if view == "相关热图":
        if method == "TM_CCOEFF_NORMED":
            intensity = (scores + 1) * 127.5
        else:
            unit = 1.0 - scores if method == "TM_SQDIFF_NORMED" else scores
            intensity = unit * 255
        return cv2.applyColorMap(
            np.rint(intensity).clip(0, 255).astype(np.uint8), cv2.COLORMAP_TURBO
        ), report
    out = bgr(a)
    if report["threshold_passed"]:
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), (36, 27, 255), 2)
    text = f"{score:.3f} ({x},{y})"
    cv2.putText(
        out, text, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA
    )
    cv2.putText(
        out,
        text,
        (4, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out, report


@op(
    SEG,
    "GrabCut 主体提取",
    "grabCut",
    "imgproc__segmentation",
    "矩形外为确定背景，框内估计前景。紧贴主体留少量余量。限 100 万像素。",
    "二值或 BGR",
    *rectangle(60, 7, 17, 60),
    num("iterations", "迭代次数", 2, 1, 5, "额外迭代可能细化边缘，计算也更慢。"),
    choice(
        "output",
        "输出",
        "前景掩模",
        ["前景掩模", "黑底主体", "白底主体"],
        "掩模为单通道 0/255，可接形状分析。",
    ),
    editor="roi",
)
def grabcut(a, x, y, width, height, iterations, output):
    h, w = a.shape[:2]
    if h * w > 1_000_000:
        raise ValueError("GrabCut 请先缩小到 100 万像素内")
    x0, y0, x1, y1 = roi(a, x, y, width, height)
    area = (x1 - x0) * (y1 - y0)
    if min(area, w * h - area) < 5:
        raise ValueError("框内和框外都须至少保留 5 个像素")
    mask = np.zeros((h, w), np.uint8)
    color = bgr(a)
    cv2.setRNGSeed(23)
    cv2.grabCut(
        color,
        mask,
        (x0, y0, x1 - x0, y1 - y0),
        np.zeros((1, 65), np.float64),
        np.zeros((1, 65), np.float64),
        iterations,
        cv2.GC_INIT_WITH_RECT,
    )
    keep = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    if output == "前景掩模":
        return keep.astype(np.uint8) * 255
    color[~keep] = 255 if output == "白底主体" else 0
    return color


@op(
    FEAT,
    "霍夫圆检测",
    "HoughCircles",
    "imgproc__feature",
    "中值平滑后用梯度法找圆，绿色圆周、红色圆心。限 100 万像素，按 OpenCV 返回顺序最多画 300 个，报告同批圆的圆心、半径和直径（像素）。",
    BGR,
    num("min_r", "最小半径 px", 140, 1, 400, "排除过小的圆。"),
    num("max_r", "最大半径 px", 190, 2, 600, "须大于最小半径，较窄区间可减少误检。"),
    num("spacing", "最小圆心距 px", 45, 8, 500, "减小可检出更密集的圆。"),
    num("edge", "边缘高阈值", 55, 10, 500, "内部 Canny 的高阈值，低阈值约为一半。"),
    num("votes", "圆心累加阈值", 70, 10, 150, "越小越容易接受不完整的圆。"),
)
def circles(a, min_r, max_r, spacing, edge, votes):
    h, w = a.shape[:2]
    if h * w > 1_000_000:
        raise ValueError("霍夫圆请先缩小至 100 万像素内")
    if min_r >= max_r:
        raise ValueError("最小半径须小于最大半径")
    g = cv2.medianBlur(gray(a), 5)
    if cv2.countNonZero(cv2.Canny(g, edge / 2, edge)) > 100000:
        raise ValueError("边缘过密，请先平滑或提高边缘阈值")
    detections = cv2.HoughCircles(
        g,
        cv2.HOUGH_GRADIENT,
        1.5,
        spacing,
        param1=edge,
        param2=votes,
        minRadius=min_r,
        maxRadius=max_r,
    )
    out = bgr(a)
    detail_limit = 300
    records = []
    detected_count = 0 if detections is None else detections.shape[1]
    if detections is not None:
        # Preserve detector order, original cap and exact rasterization.
        # The floating-point measurement and integer overlay are distinct.
        for fx, fy, fr in detections[0, :detail_limit]:
            x, y, r = np.rint([fx, fy, fr]).astype(int)
            cv2.circle(out, (x, y), r, (80, 250, 55), 2, cv2.LINE_AA)
            cv2.circle(out, (x, y), 3, (30, 35, 255), -1)
            records.append(
                {
                    "center_xy": [round(float(fx), 3), round(float(fy), 3)],
                    "radius_px": round(float(fr), 3),
                    "diameter_px": round(2 * float(fr), 3),
                    "drawn_center_xy": [int(x), int(y)],
                    "drawn_radius_px": int(r),
                }
            )
    # Stable reading order for the same displayed set, independent of native
    # ordering of tied detections. Sorting must never alter the old overlay.
    records.sort(
        key=lambda c: (
            c["center_xy"][1],
            c["center_xy"][0],
            c["radius_px"],
            c["diameter_px"],
            c["drawn_center_xy"],
            c["drawn_radius_px"],
        )
    )
    return out, {
        "input_wh": [w, h],
        "detected_count": detected_count,
        "drawn_count": len(records),
        "detail_limit": detail_limit,
        "truncated": detected_count > detail_limit,
        "circles": records,
    }


@op(
    FILTER,
    "非局部均值去噪",
    "fastNlMeansDenoising",
    "photo__denoise",
    "按相似图块加权灰度像素，模板固定为 5×5，限 100 万像素。",
    GRAY,
    num("strength", "去噪强度 h", 10, 1, 50, "值越大越能抹去噪声，也可能损失纹理。"),
    num("window", "搜索窗边长 px", 13, 7, 25, "奇数，越大可比较更多图块。", 2),
)
def nlmeans(a, strength, window):
    if a.shape[0] * a.shape[1] > 1_000_000:
        raise ValueError("非局部均值请先缩小至 100 万像素内")
    return cv2.fastNlMeansDenoising(gray(a), None, strength, 5, window)


@op(
    FILTER,
    "傅里叶幅度谱",
    "dft",
    CORE,
    "二维灰度频谱，直流分量移至中心。亮点表示强周期分量，按 log(1+幅度) 归一化。",
    GRAY,
    choice(
        "dc", "均值", "去除", ["去除", "保留"], "去均值可减弱中心亮点，使弱周期更明显。"
    ),
    choice(
        "window",
        "窗函数",
        "汉宁",
        ["汉宁", "无"],
        "汉宁窗减弱边界不连续引起的频谱泄漏。",
    ),
)
def spectrum(a, dc, window):
    g = np.float32(gray(a))
    h, w = g.shape
    if dc == "去除":
        g -= g.mean()
    if window == "汉宁":
        if min(w, h) < 3:
            raise ValueError("汉宁窗要求宽高至少为 3")
        g *= cv2.createHanningWindow((w, h), cv2.CV_32F)
    freq = cv2.dft(g, flags=cv2.DFT_COMPLEX_OUTPUT)
    return stretch(
        np.fft.fftshift(np.log1p(cv2.magnitude(freq[:, :, 0], freq[:, :, 1])))
    )


@op(
    FILTER,
    "频域高低通",
    "idft",
    CORE,
    "灰度频谱乘高斯权重后逆变换，边界视为周期延拓。高通取绝对值显示。",
    GRAY,
    choice(
        "mode", "模式", "低通", ["低通", "高通"], "低通保留缓慢变化，高通突出细节。"
    ),
    num(
        "cutoff",
        "频率标准差 %",
        12,
        1,
        100,
        "相对于奈奎斯特频率。值越大，低通保留的细节越多。",
    ),
    num("gain", "结果增益", 1.0, 0.1, 6, "放大逆变换绝对值，超过 255 截断。", 0.1),
)
def frequency(a, mode, cutoff, gain):
    g = gray(a)
    h, w = g.shape
    x = np.float32(np.fft.fftfreq(w))
    y = np.float32(np.fft.fftfreq(h))
    filt = np.exp(-(x * x + (y * y)[:, None]) / (2 * (cutoff / 200) ** 2))
    if mode == "高通":
        filt = 1 - filt
    f = cv2.dft(np.float32(g), flags=cv2.DFT_COMPLEX_OUTPUT)
    f *= filt[:, :, None]
    out = cv2.idft(f, flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    return cv2.convertScaleAbs(out, alpha=gain)


@op(
    SEG,
    "连通域筛选",
    "connectedComponentsWithStatsWithAlgorithm",
    SHAPE,
    "灰度阈值分割后按面积、外接框宽高比与是否触边筛选。返回掩模，可继续分析。限 150 万像素。",
    MASK,
    level,
    area,
    num("max_area", "最大面积 %", 100, 0.1, 100, "以整张图的像素数为基准。", 0.1),
    num(
        "min_ratio", "最小宽高比", 0.0, 0, 10, "外接矩形宽除以高，0 表示无下限。", 0.05
    ),
    num("max_ratio", "最大宽高比", 0.0, 0, 30, "0 表示无上限。", 0.05),
    choice(
        "edge", "触边区域", "保留", ["保留", "去除"], "去除贴边的连通块可减少背景干扰。"
    ),
    choice(
        "mode",
        "保留对象",
        "全部",
        ["全部", "最大一个"],
        "只在通过以上筛选的区域中比较面积。",
    ),
)
def region_filter(a, level, area, max_area, min_ratio, max_ratio, edge, mode):
    h, w = a.shape[:2]
    if h * w > 1_500_000:
        raise ValueError("连通域请先缩小至 150 万像素内")
    if max_ratio and max_ratio < min_ratio:
        raise ValueError("最大宽高比须大于等于最小宽高比，或设为 0")
    mask = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    _, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        mask, 8, cv2.CV_32S, cv2.CCL_SAUF
    )
    x, y, bw, bh, size = stats.T
    eligible = (
        (size >= area) & (size <= w * h * max_area / 100) & (bw >= bh * min_ratio)
    )
    eligible[0] = False
    if max_ratio:
        eligible &= bw <= bh * max_ratio
    if edge == "去除":
        eligible &= (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
    if mode == "最大一个" and eligible.any():
        idx = np.argmax(size * eligible)
        eligible[:] = False
        eligible[idx] = True
    return eligible[labels].astype(np.uint8) * 255


@op(
    FEAT,
    "多边形拟合",
    "approxPolyDP",
    SHAPE,
    "拟合阈值图的外轮廓，青色为简化边界，红点为顶点，数字为顶点数。最多绘制面积最大的 200 个对象。",
    BGR,
    level,
    area,
    num(
        "epsilon",
        "逼近误差 %",
        2.0,
        0.1,
        15,
        "以闭合轮廓周长为基准。越大通常顶点越少。",
        0.1,
    ),
    num("sides", "指定顶点数", 0, 0, 30, "0 表示不限，例如设为 4 只保留四边形。"),
)
def polygons(a, level, area, epsilon, sides):
    if a.shape[0] * a.shape[1] > 1_500_000:
        raise ValueError("多边形拟合请先缩小至 150 万像素内")
    mask = cv2.threshold(gray(a), level, 255, cv2.THRESH_BINARY)[1]
    curves, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = bgr(a)
    count = 0
    for c in sorted(curves, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < area or count >= 200:
            break
        pts = cv2.approxPolyDP(c, epsilon * cv2.arcLength(c, True) / 100, True)
        if sides and len(pts) != sides:
            continue
        count += 1
        cv2.polylines(out, [pts], True, (235, 250, 10), 2)
        for x, y in pts.reshape(-1, 2):
            cv2.circle(out, (x, y), 3, (60, 30, 245), -1)
        x, y, w, h = cv2.boundingRect(pts)
        cv2.putText(
            out,
            str(len(pts)),
            (x + w // 2, y + h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (40, 70, 255),
            2,
        )
    return out
