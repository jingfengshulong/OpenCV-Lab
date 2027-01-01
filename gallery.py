"""图鉴只执行注册表中的一个算子。推荐图和组内例值由本机统一提供。"""

import cv2

from engine import run
from operators import OPS
from sample import DEMOS, clean_chart, flange_mask

LIMIT = 384
# 同组使用相同的底图。变体共享一个算子 ID，独立于算子计数。
GROUPS = {
    "平滑与降噪": (
        "paper",
        [
            "gaussian",
            "average",
            "median",
            "bilateral",
            "nlmeans",
            "preserve",
            "guided_smooth",
        ],
    ),
    "阈值": (
        "paper",
        ["binary", "otsu", "adaptive", "sauvola", "hysteresis", "triangle"],
    ),
    "形态学": (
        "flange",
        [
            ("morphology", {"mode": m})
            for m in ["腐蚀", "膨胀", "开运算", "闭运算", "梯度", "顶帽", "黑帽"]
        ],
    ),
    "边缘": (
        "sample",
        ["sobel", "scharr", "laplacian", "canny", "phase_color", "lsd", "polar_lines"],
    ),
    "色彩空间": (
        "card",
        [("color_atlas", {"space": m}) for m in ["BGR", "HSV", "Lab", "YCrCb"]],
    ),
    "主体掩码": (
        "shell",
        ["paint_mask", "seed_cut", "seed_water", "lab_key", "grabcut", "hull_mask"],
    ),
    "局部特征": (
        "atlas",
        [
            "orb",
            "sift",
            "akaze",
            "brisk",
            "corners",
            "harris",
            "mser_regions",
            ("corners", {"refine": "亚像素"}),
        ],
    ),
    "色调与对比": (
        "card",
        [
            ("tone_curve", {"y64": 32, "y192": 224}),
            ("tone_curve", {"y0": 255, "y64": 191, "y128": 127, "y192": 63, "y255": 0}),
        ],
    ),
}
RECOMMENDED = {
    "reconstruction_chart": "morph_reconstruct morph_prominence",
    "chessboard": "chessboard_corners",
    "lens_grid": "lens_correct calibrated_lens",
    "blurred_chart": "psf_restore",
    "stripe_chart": "notch_reject",
    "paper": "local_normalize mser_regions guided_smooth triangle seeded_noise histogram_match equalize clahe flat_field retinex sauvola adaptive nlmeans hysteresis",
    "fabrics": "detail_enhance lbp_compare hog_compare hog_cells dct_restore psf_blur ssim_map custom_filter custom_filter5 gabor local_std texture_code spectrum frequency dct_map coherence",
    "shapes": "zero_crossing contour_line polar_lines circles components region_filter template distance_map fill_holes skeleton guo_hall align_axis polygons measure contour_tree voronoi hitmiss",
    "card": "tone_curve deltae76 channel tint color_atlas white_balance chromaticity perspective mix_planes",
    "flange": "contour_fourier_compare nearest_seed mask_logic rotated_crop ellipse_fit hull_mask seed_water shape_compare mask_metrics mask_boundary landmark_affine",
    "damage": "retouch",
    "shell": "paint_mask seed_cut lab_key grabcut",
    "atlas": "corners orb sift akaze brisk phase_shift ecc_align",
    "oblique": "match_lines register_pair pair_diff pair_blend pair_mask pair_hist",
}
SOURCES = {key: name for name, keys in RECOMMENDED.items() for key in keys.split()}


def ecc_demo_matrix(a):
    h, w = a.shape[:2]
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), 2, 1)
    matrix[:, 2] += [3, 2]
    return matrix


def demo_refs(samples):
    a = samples["atlas"]
    shifted = cv2.copyMakeBorder(a, 0, 0, 24, 0, cv2.BORDER_WRAP)[
        :, : a.shape[1]
    ].copy()
    # 教学参考：同尺寸支架，前景右移并去掉小区域，故意留下误检和漏检。
    flange = cv2.threshold(
        cv2.cvtColor(samples["flange"], cv2.COLOR_BGR2GRAY), 127, 255, cv2.THRESH_BINARY
    )[1]
    shifted_mask = cv2.copyMakeBorder(flange, 0, 0, 18, 0, cv2.BORDER_CONSTANT)[
        :, : flange.shape[1]
    ].copy()
    cv2.circle(shifted_mask, (405, 236), 29, 0, -1)
    fabric = samples["fabrics"]
    soft = fabric.copy()
    cut = fabric.shape[1] // 2
    soft[:, cut:] = cv2.GaussianBlur(fabric, (15, 15), 3)[:, cut:]
    recolored = samples["card"].copy()
    right = recolored[:, recolored.shape[1] // 2 :]
    right[:] = cv2.cvtColor(right, cv2.COLOR_BGR2RGB)
    return {
        "demo-clean-chart": ("未模糊的几何标板", clean_chart(samples["shapes"])),
        "demo-card-colors": ("色卡右半侧红蓝交换", recolored),
        "demo-paper-light": (
            "提亮的纸张缩略图",
            cv2.convertScaleAbs(
                cv2.resize(
                    samples["paper"], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA
                ),
                alpha=0.70,
                beta=75,
            ),
        ),
        "demo-flange-truth": ("支架几何标注（含六孔）", flange_mask()),
        "demo-fabric-soft": ("织纹右半侧虚焦", soft),
        "demo-flange-label": ("错位支架标注（教学示例）", shifted_mask),
        "atlas": ("航图原版", a),
        "demo-patch": ("灯塔局部", samples["sample"][100:245, 610:740].copy()),
        "demo-mask": (
            "支架亮度遮罩",
            cv2.threshold(
                cv2.cvtColor(samples["flange"], cv2.COLOR_BGR2GRAY),
                115,
                255,
                cv2.THRESH_BINARY,
            )[1],
        ),
        "demo-ecc": (
            "航图中心逆时针 2°、右 3 下 2 px",
            cv2.warpAffine(a, ecc_demo_matrix(a), a.shape[1::-1]),
        ),
        "demo-shift": ("航图右移 24 px", shifted),
        "demo-flange-rotated": (
            "支架顺时针旋转 90°",
            cv2.rotate(samples["flange"], cv2.ROTATE_90_CLOCKWISE),
        ),
    }


def entry(key, source=None, changes=None):
    ref = None
    if OPS[key]["external"]:
        ref = {
            "external_match": "demo-patch",
            "shape_compare": "demo-flange-rotated",
            "contour_fourier_compare": "demo-flange-rotated",
            "landmark_affine": "demo-flange-rotated",
            "histogram_match": "demo-paper-light",
            "ssim_map": "demo-fabric-soft",
            "hog_compare": "demo-fabric-soft",
            "lbp_compare": "demo-fabric-soft",
            "deltae76": "demo-card-colors",
            "mask_metrics": "demo-flange-label",
            "mask_boundary": "demo-flange-label",
            "mask_logic": "demo-mask",
            "nearest_seed": "demo-flange-truth",
            "ecc_align": "demo-ecc",
            "phase_shift": "demo-shift",
        }.get(key, "atlas")
    return {
        "op": key,
        "source": source or SOURCES.get(key, "sample"),
        "ref": ref,
        "changes": changes or {},
    }


def catalog():
    cards = {k: entry(k) for k in OPS}
    groups = {}
    for group, (source, items) in GROUPS.items():
        ids = []
        for i, item in enumerate(items):
            key, changes = (item, {}) if isinstance(item, str) else item
            card = f"group-{len(groups)}-{i}"
            cards[card] = entry(key, source, changes)
            ids.append(card)
        groups[group] = ids
    return {"limit": LIMIT, "cards": cards, "groups": groups}


CATALOG = catalog()


def small(a, scale=None):
    h, w = a.shape[:2]
    factor = min(1, LIMIT / max(h, w)) if scale is None else scale
    if factor == 1:
        return a
    return cv2.resize(
        a,
        (max(1, round(w * factor)), max(1, round(h * factor))),
        interpolation=cv2.INTER_AREA,
    )


def render_card(body, samples, refs, cache, templates):
    card_id = body.get("card")
    source = body.get("source", "recommended")
    if (
        type(card_id) is not str
        or card_id not in CATALOG["cards"]
        or type(source) is not str
    ):
        raise ValueError("图鉴条目或来源无效")
    if set(body) - {"card", "source", "token", "template"}:
        raise ValueError("每次只能请求一张图鉴卡片，参数由注册表提供")
    card = CATALOG["cards"][card_id]
    key = card["op"]
    if source == "current":
        token = body.get("token")
        if type(token) is not str or (token not in cache and token not in samples):
            raise ValueError("原图已失效，请重新上传")
        a = samples[token] if token in samples else cache[token]
        name = "当前原图"
        patch = body.get("template")
    else:
        token = card["source"] if source == "recommended" else source
        if token not in samples:
            raise ValueError("内置图无效")
        name = DEMOS[token][0]
        a = samples[token]
        patch = card["ref"]
    ref = None
    ref_name = None
    if card["ref"]:
        if type(patch) is not str:
            raise ValueError("需要第二张图。可打开推荐样例，或在工作区上传参考图。")
        ref_name, ref = (
            refs[patch] if patch in refs else ("当前参考", templates.get(patch))
        )
        if ref is None:
            raise ValueError("参考图缓存已失效，请重新上传参考图")
        if key == "external_match":
            if ref.shape[0] > a.shape[0] or ref.shape[1] > a.shape[1]:
                raise ValueError("模板大于原图，请改用推荐样例")
        elif (
            key not in ("match_lines", "register_pair", "pair_hist")
            and ref.shape[:2] != a.shape[:2]
        ):
            if key not in (
                "shape_compare",
                "histogram_match",
                "landmark_affine",
                "contour_fourier_compare",
            ):
                raise ValueError("两图尺寸不同，不能用缩略图规避同尺寸要求")
        ref = small(
            ref, min(1, LIMIT / max(a.shape[:2])) if key == "external_match" else None
        )
    img = small(a)
    if min(img.shape[:2]) < 8:
        raise ValueError("缩小后短边不足 8 像素，请改用推荐样图")
    params = {p["key"]: p["default"] for p in OPS[key]["params"]}
    params.update(card["changes"])
    # Intrinsics describe the original pixel grid, never the thumbnail.
    out = run(a if key == "calibrated_lens" else img, key, params, ref)
    return (
        img,
        small(out),
        {
            "source": name,
            "reference": ref_name,
            "original": list(a.shape[1::-1]),
            "output": list(out.shape[1::-1]),
            "refSize": list(ref.shape[1::-1]) if ref is not None else None,
        },
    )
