"""局部特征、配准和双图运算。HELPERS 声明导出脚本所需的辅助函数。"""

import cv2
import numpy as np

from pair_math import (
    correspond,
    feature_input,
    keypoint_map,
    overlap_gray_metrics,
    require_reference,
    same_grid,
)
from runtime import bgr, bounds, gray
from standard_ops import BGR, SAME, choice, num, op

LOCAL = "局部特征与配准"
PAIR = "双图运算"
COUNT = num(
    "count",
    "关键点上限",
    450,
    30,
    1500,
    "按响应从高到低保留，实际数量受图像与检测参数影响。",
)
LIMIT = "短边 ≥48 px，≤100 万像素"
SOURCE = "本步输入与参考图各" + LIMIT
END = (
    " 圆环和短线表示尺度和方向，标记图仅供末步查看。报告区分检测器返回数与实际绘制数。"
)


@op(
    LOCAL,
    "SIFT 关键点",
    "SIFT_create",
    "features2d",
    "尺度空间极值检测，适合观察缩放与旋转。" + END,
    BGR,
    COUNT,
    num(
        "contrast",
        "对比度阈值",
        0.04,
        0.01,
        0.20,
        "越高越排斥低对比度点，内部除以每组层数。",
        0.01,
    ),
    num("edge", "边缘阈值", 10, 2, 30, "越大允许保留的边缘响应越多。"),
    num("layers", "每组层数", 3, 1, 5, "尺度空间每个 octave 的层数。"),
    source=LIMIT,
)
def sift(a, count, contrast, edge, layers):
    detector = cv2.SIFT_create(
        nfeatures=count,
        nOctaveLayers=layers,
        contrastThreshold=contrast,
        edgeThreshold=edge,
    )
    return keypoint_map(a, detector, count)


@op(
    LOCAL,
    "AKAZE 关键点",
    "AKAZE_create",
    "features2d",
    "在非线性扩散尺度空间检测局部结构。" + END,
    BGR,
    COUNT,
    num(
        "threshold",
        "响应阈值 × 10⁻⁴",
        10,
        1,
        100,
        "传给 threshold 的值为此数除以一万，越小检测越多。",
    ),
    num("octaves", "尺度组数", 4, 1, 5, "范围越广越容易覆盖大结构。"),
    source=LIMIT,
)
def akaze(a, count, threshold, octaves):
    detector = cv2.AKAZE_create(threshold=threshold / 10000, nOctaves=octaves)
    return keypoint_map(a, detector, count)


@op(
    LOCAL,
    "BRISK 关键点",
    "BRISK_create",
    "features2d",
    "用尺度空间的快速角点检测观察纹理。" + END,
    BGR,
    COUNT,
    num("threshold", "AGAST 阈值", 30, 20, 120, "越大越偏向高对比度角点。"),
    num("octaves", "尺度组数", 3, 0, 4, "设为 0 时只使用原图尺度。"),
    source=LIMIT,
)
def brisk(a, count, threshold, octaves):
    detector = cv2.BRISK_create(thresh=threshold, octaves=octaves)
    return keypoint_map(a, detector, count)


MATCH = (
    choice(
        "method",
        "描述子",
        "SIFT",
        ["SIFT", "AKAZE", "BRISK", "ORB"],
        "SIFT 使用 L2，其他三种默认二进制描述子使用 Hamming。",
    ),
    num(
        "count",
        "每图关键点上限",
        850,
        50,
        1500,
        "每图按响应保留后计算描述子，控制暴力匹配开销。",
    ),
    choice(
        "check",
        "候选筛选",
        "比值 + 互检",
        ["比值 + 互检", "比值", "互检"],
        "互检要求双向第一近邻一致。组合模式还要求通过正向比值测试。",
    ),
    num(
        "ratio",
        "近邻距离比",
        0.75,
        0.4,
        0.99,
        "正向最近距离须小于次近距离乘此值。仅互检时忽略。",
        0.01,
    ),
)
TOL = num(
    "tolerance",
    "内点阈值 (px)",
    3,
    0.5,
    10,
    "RANSAC 及复核使用的参考图正向重投影误差上限。不估计模型时忽略。",
    0.5,
)


@op(
    LOCAL,
    "双图匹配连线",
    "BFMatcher",
    "features2d",
    "左为本步输入，右为参考。绿为内点，橙为剔除点，蓝为未验证候选。仅末步展示，重复纹理可能误配。",
    "横向拼接 BGR",
    *MATCH,
    choice(
        "model",
        "几何验证",
        "单应",
        ["单应", "仿射", "不估计"],
        "平面透视选单应，平移、旋转与剪切可选仿射。不估计仅展示候选。",
    ),
    TOL,
    num(
        "limit",
        "绘制上限",
        65,
        1,
        250,
        "按描述子距离升序绘制，数据文件保留全部筛选后的候选。",
    ),
    external=True,
    source=SOURCE,
)
def match_lines(
    a, method, count, check, ratio, model, tolerance, limit, *, template_image=None
):
    ref = require_reference(template_image)
    w = a.shape[1] + ref.shape[1]
    h = max(a.shape[0], ref.shape[0])
    bounds(w, h)
    _, info = correspond(a, ref, method, count, check, ratio, model, tolerance)
    out = np.full((h, w, 3), (36, 27, 20), np.uint8)
    out[: a.shape[0], : a.shape[1]] = bgr(a)
    out[: ref.shape[0], a.shape[1] :] = bgr(ref)
    for x, y, u, v, _, ok, _ in info["matches"][:limit]:
        color = {None: (255, 176, 65), True: (83, 246, 106), False: (29, 107, 255)}[ok]
        p = (round(x), round(y))
        q = (round(u) + a.shape[1], round(v))
        cv2.line(out, p, q, color, 1, cv2.LINE_AA)
        for point in [p, q]:
            cv2.circle(out, point, 3, (29, 24, 20), 2, cv2.LINE_AA)
            cv2.circle(out, point, 2, color, -1, cv2.LINE_AA)
    return out, info


@op(
    LOCAL,
    "特征配准",
    "findHomography",
    "calib3d",
    "将本步输入映射至参考坐标。单应用于近似平面，仿射不描述透视。重复纹理与视差可能误导模型。",
    "参考尺寸 · 原通道 / 灰度 / BGR",
    *MATCH,
    choice(
        "model",
        "几何模型",
        "单应",
        ["单应", "仿射"],
        "findHomography 或 estimateAffine2D。至少 6 内点、占比 ≥25%，且两侧各覆盖 ≥0.5%。",
    ),
    TOL,
    choice(
        "view",
        "输出",
        "配准图",
        ["配准图", "有效掩码", "重叠差异", "重叠叠加"],
        "配准图保留输入通道。掩码为完整插值覆盖区。灰度绝对差或等权混合仅显示有效区，其他像素填黑；灰度误差与 PSNR 均排除无效像素。",
    ),
    external=True,
    source=SOURCE,
)
def register_pair(
    a, method, count, check, ratio, model, tolerance, view, *, template_image=None
):
    ref = require_reference(template_image)
    matrix, info = correspond(a, ref, method, count, check, ratio, model, tolerance)
    size = ref.shape[1], ref.shape[0]

    def warp(img):
        if model == "仿射":
            return cv2.warpAffine(img, matrix[:2], size, flags=cv2.INTER_LINEAR)
        return cv2.warpPerspective(img, matrix, size, flags=cv2.INTER_LINEAR)

    valid = warp(np.ones(a.shape[:2], np.float32)) >= 1.0
    if not valid.any():
        raise ValueError("变换后没有有效重叠区域")
    aligned = warp(a)
    diff = cv2.absdiff(gray(aligned), gray(ref))
    info.update(overlap_gray_metrics(diff, valid))
    if view == "有效掩码":
        return valid.astype(np.uint8) * 255, info
    if view == "重叠差异":
        aligned = diff
    if view == "重叠叠加":
        aligned = cv2.addWeighted(bgr(aligned), 0.5, bgr(ref), 0.5, 0)
    aligned[~valid] = 0
    return aligned, info


@op(
    PAIR,
    "双图绝对差",
    "absdiff",
    "core__array",
    "比较同尺寸对齐图像。差图可放大显示，MAE、MSE、RMSE 和 PSNR 始终按所选通道的原始差值计算。",
    "灰度 / BGR",
    choice(
        "space",
        "计算通道",
        "灰度",
        ["灰度", "BGR"],
        "灰度先各自转换再相减，BGR 按通道独立计算。",
    ),
    num("gain", "显示增益", 1, 1, 10, "放大绝对差，超过 255 截断。"),
    source="同尺寸双图",
    external=True,
)
def pair_diff(a, space, gain, *, template_image=None):
    ref = same_grid(a, template_image)
    convert = gray if space == "灰度" else bgr
    diff = cv2.absdiff(convert(a), convert(ref))
    gray_diff = diff if space == "灰度" else cv2.absdiff(gray(a), gray(ref))
    # Accumulate over channel samples, not pixel-vector lengths. Never square in uint8.
    mse = cv2.norm(diff, cv2.NORM_L2SQR) / diff.size
    rmse = float(np.sqrt(mse))
    return cv2.convertScaleAbs(diff, alpha=gain), dict(
        mae=float(diff.mean()),
        mse=mse,
        rmse=rmse,
        psnr_db=float(20 * np.log10(255.0 / rmse)) if rmse else None,
        size=list(diff.shape[:2][::-1]),
        mae_gray=float(gray_diff.mean()),
        max_gray=int(gray_diff.max()),
    )


@op(
    PAIR,
    "双图加权叠加",
    "addWeighted",
    "core__array",
    "在 8 位 BGR 上交叉淡化，观察双边缘或错位。",
    BGR,
    num(
        "weight",
        "输入图权重",
        0.5,
        0,
        1,
        "参考图权重为 1 减此值。0 只看参考，1 只看本步输入。",
        0.01,
    ),
    source="同尺寸双图",
    external=True,
)
def pair_blend(a, weight, *, template_image=None):
    ref = same_grid(a, template_image)
    return cv2.addWeighted(bgr(a), weight, bgr(ref), 1 - weight, 0)


@op(
    PAIR,
    "参考图遮罩",
    "copyTo",
    "core__array",
    "将第二图亮度转成硬遮罩，选取本步输入像素，未选区域填黑。透明 PNG 解码时已丢弃 alpha。",
    SAME,
    num(
        "level",
        "亮度界线",
        127,
        0,
        255,
        "保留亮侧时选取严格大于界线的区域，暗侧包含等号。",
    ),
    choice(
        "side",
        "保留区域",
        "亮侧",
        ["亮侧", "暗侧"],
        "遮罩取自参考图灰度，输入图保持原通道。",
    ),
    source="同尺寸双图",
    external=True,
)
def pair_mask(a, level, side, *, template_image=None):
    ref = same_grid(a, template_image)
    mode = cv2.THRESH_BINARY if side == "亮侧" else cv2.THRESH_BINARY_INV
    mask = cv2.threshold(gray(ref), level, 255, mode)[1]
    return cv2.copyTo(a, mask)


@op(
    PAIR,
    "双图直方图比较",
    "compareHist",
    "imgproc__hist",
    "比较两图各自归一化的全图分布，忽略像素位置。可检查检索预处理对颜色分布的影响。灰度图请选灰度。",
    "灰度 / 同输入",
    choice(
        "space",
        "分布",
        "HSV H-S",
        ["HSV H-S", "Lab a-b", "灰度"],
        "H-S 统计色相和饱和度，a-b 统计色度，两者均忽略明度。灰度只比较亮度。",
    ),
    num(
        "bins",
        "每轴分箱数",
        16,
        2,
        64,
        "彩色用二维联合直方图。分箱越细，越容易受色偏和噪声影响。",
    ),
    choice(
        "view",
        "输出",
        "偏多区域",
        ["偏多区域", "重合区域", "保留输入"],
        "偏多图越亮，参考图中该箱占比相对输入越低。重合图取反。保留输入只测量，方便继续处理。",
    ),
    source="灰度或 BGR 双图，可不同尺寸",
    external=True,
)
def pair_hist(a, space, bins, view, *, template_image=None):
    ref = require_reference(template_image)
    if space == "灰度":
        convert = gray
        channels, ranges = [0], [0, 256]
    else:
        hsv = space == "HSV H-S"
        channels = [0, 1] if hsv else [1, 2]
        ranges = [0, 180 if hsv else 256, 0, 256]

        def convert(img):
            return cv2.cvtColor(
                bgr(img), cv2.COLOR_BGR2HSV if hsv else cv2.COLOR_BGR2Lab
            )

    def distribution(img):
        counts = cv2.calcHist([img], channels, None, [bins] * len(channels), ranges)
        return counts / (img.shape[0] * img.shape[1])

    src = convert(a)
    p, q = distribution(src), distribution(convert(ref))
    # 相同分布固定为精确端点，避免 float32 归一化产生微小差异。
    if np.array_equal(p, q):
        info = dict(intersection=1.0, bhattacharyya=0.0)
    else:
        info = dict(
            intersection=min(1.0, cv2.compareHist(p, q, cv2.HISTCMP_INTERSECT)),
            bhattacharyya=cv2.compareHist(p, q, cv2.HISTCMP_BHATTACHARYYA),
        )
    if view == "保留输入":
        return a, info

    # 将每个箱的重合质量均分给命中该箱的输入像素，量化前全图均值即直方图交集。
    overlap = np.minimum(p, q)
    np.divide(overlap, p, out=overlap, where=p > 0)
    image = cv2.calcBackProject([src], channels, overlap, ranges, 255)
    return (cv2.bitwise_not(image) if view == "偏多区域" else image), info


HELPERS = {}
for func in [sift, akaze, brisk]:
    HELPERS[func.__name__] = (feature_input, keypoint_map)
for func in [match_lines, register_pair]:
    HELPERS[func.__name__] = (require_reference, feature_input, correspond)
HELPERS["register_pair"] += (overlap_gray_metrics,)
for func in [pair_diff, pair_blend, pair_mask]:
    HELPERS[func.__name__] = (require_reference, same_grid)
HELPERS["pair_hist"] = (require_reference,)
