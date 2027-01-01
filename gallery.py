"""图鉴只执行注册表中的一个算子。推荐图和组内例值由本机统一提供。"""

import cv2

from engine import run
from operators import OPS
from sample import DEMOS

LIMIT = 384
# 同组使用相同的底图。变体共享一个算子 ID，独立于算子计数。
GROUPS = {
    "平滑与降噪": (
        "paper",
        ["gaussian", "average", "median", "bilateral", "nlmeans", "preserve"],
    ),
    "阈值": ("paper", ["binary", "otsu", "adaptive", "sauvola", "hysteresis"]),
    "形态学": (
        "flange",
        [
            ("morphology", {"mode": m})
            for m in ["腐蚀", "膨胀", "开运算", "闭运算", "梯度", "顶帽", "黑帽"]
        ],
    ),
    "边缘": ("sample", ["sobel", "scharr", "laplacian", "canny", "phase_color", "lsd"]),
    "色彩空间": (
        "card",
        [("color_atlas", {"space": m}) for m in ["BGR", "HSV", "Lab", "YCrCb"]],
    ),
    "主体掩码": (
        "shell",
        ["paint_mask", "seed_cut", "seed_water", "lab_key", "grabcut", "hull_mask"],
    ),
    "局部特征": ("atlas", ["orb", "sift", "akaze", "brisk", "corners", "harris"]),
}
RECOMMENDED = {
    "paper": "equalize clahe flat_field retinex sauvola adaptive nlmeans hysteresis",
    "fabrics": "gabor local_std texture_code spectrum frequency dct_map coherence",
    "shapes": "circles components region_filter template distance_map fill_holes skeleton align_axis polygons measure voronoi hitmiss",
    "card": "channel tint color_atlas white_balance chromaticity perspective mix_planes",
    "flange": "mask_logic ellipse_fit hull_mask seed_water",
    "damage": "retouch",
    "shell": "paint_mask seed_cut lab_key grabcut",
    "atlas": "orb sift akaze brisk phase_shift",
    "oblique": "match_lines register_pair pair_diff pair_blend pair_mask pair_hist",
}
SOURCES = {key: name for name, keys in RECOMMENDED.items() for key in keys.split()}


def demo_refs(samples):
    a = samples["atlas"]
    shifted = cv2.copyMakeBorder(a, 0, 0, 24, 0, cv2.BORDER_WRAP)[
        :, : a.shape[1]
    ].copy()
    return {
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
        "demo-shift": ("航图右移 24 px", shifted),
    }


def entry(key, source=None, changes=None):
    ref = None
    if OPS[key]["external"]:
        ref = {
            "external_match": "demo-patch",
            "mask_logic": "demo-mask",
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
        if type(patch) is not str or (patch not in refs and patch not in templates):
            raise ValueError("需要第二张图。可打开推荐样例，或在工作区上传参考图。")
        ref_name, ref = refs[patch] if patch in refs else ("当前参考", templates[patch])
        if key == "external_match":
            if ref.shape[0] > a.shape[0] or ref.shape[1] > a.shape[1]:
                raise ValueError("模板大于原图，请改用推荐样例")
        elif (
            key not in ("match_lines", "register_pair", "pair_hist")
            and ref.shape[:2] != a.shape[:2]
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
    out = run(img, key, params, ref)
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
