"""Binary-mask nesting with OpenCV's full border hierarchy."""

import cv2
import numpy as np

from runtime import gray
from standard_ops import BGR, FEAT, MASK, MORPH, choice, num, op


@op(
    FEAT,
    "孔洞与嵌套轮廓",
    "findContours",
    "imgproc__shape",
    "RETR_TREE 追踪所有边界。前景 8 连通、背景 4 连通；连到图边的背景不是孔。青线为前景外沿（含孔中岛），橙线为孔沿。仅用于检查；限 100 万像素。",
    BGR,
    num("level", "灰度阈值", 127, 0, 255, "亮前景取灰度 > 阈值，暗前景取灰度 ≤ 阈值。"),
    choice(
        "polarity",
        "前景极性",
        "亮前景",
        ["亮前景", "暗前景"],
        "选择哪些像素构成待分析的零件。",
    ),
)
def contour_tree(a, level, polarity):
    if a.shape[0] * a.shape[1] > 1_000_000:
        raise ValueError(
            "孔洞与嵌套轮廓限 100 万像素，请先缩放或裁剪；缩放可能改变细孔。"
        )
    mode = cv2.THRESH_BINARY if polarity == "亮前景" else cv2.THRESH_BINARY_INV
    mask = cv2.threshold(gray(a), level, 255, mode)[1]
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    depths = [-1] * len(contours)
    groups = [[], []]
    records = []
    roots = 0
    for i, contour in enumerate(contours):
        # Do not assume OpenCV returns ancestors before their children.
        j, unresolved = i, []
        while j >= 0 and depths[j] < 0:
            unresolved.append(j)
            j = int(hierarchy[0, j, 3])
        depth = -1 if j < 0 else depths[j]
        while unresolved:
            depth += 1
            depths[unresolved.pop()] = depth
        depth = depths[i]
        parent = int(hierarchy[0, i, 3])
        roots += parent < 0
        groups[depth % 2].append(contour)
        if i < 64:
            records.append(
                dict(
                    id=i,
                    parent=None if parent < 0 else parent,
                    depth=depth,
                    contour_area_px2=cv2.contourArea(contour),
                )
            )
    out = cv2.cvtColor(mask // 4, cv2.COLOR_GRAY2BGR)
    for lines, color in zip(groups, ((215, 208, 42), (30, 135, 255)), strict=True):
        if lines:
            cv2.drawContours(out, lines, -1, color, 1)
    components, holes = map(len, groups)
    return out, dict(
        foreground_connectivity=8,
        background_connectivity=4,
        outermost_count=roots,
        foreground_components=components,
        holes=holes,
        euler=components - holes,
        max_depth=max(depths, default=None),
        contour_count=len(contours),
        records=records,
        detail_limit=64,
        truncated=len(contours) > 64,
    )


@op(
    MORPH,
    "拓扑细化（Guo–Hall）",
    "threshold",
    "imgproc__misc",
    "阈值化后用 NumPy 实现 Guo–Hall 双子步细化；前景 8 连通、背景 4 连通，图外为背景。保留孤点与单邻居端点，不保证处处单像素宽或几何居中。",
    MASK,
    num("level", "灰度阈值", 127, 0, 255, "亮前景取 > 阈值，暗前景取 ≤ 阈值。"),
    choice(
        "polarity",
        "前景极性",
        "亮前景",
        ["亮前景", "暗前景"],
        "输出始终为白前景、黑背景。",
    ),
    num(
        "limit",
        "最大轮数",
        64,
        1,
        128,
        "每轮两个同步子步；仅整轮无删除才确认收敛。另限 100 万像素、3200 万像素子步。",
    ),
)
def guo_hall(a, level, polarity, limit):
    h, w = a.shape[:2]
    if h * w > 1_000_000:
        raise ValueError("拓扑细化限 100 万像素，请先缩放或裁剪。")
    mode = cv2.THRESH_BINARY if polarity == "亮前景" else cv2.THRESH_BINARY_INV
    buf = np.pad(cv2.threshold(gray(a), level, 1, mode)[1], 1)
    center = buf[1:-1, 1:-1]
    before = int(center.sum())
    # These uint8 views (0 or 1) remain live across both simultaneous substeps.
    p2, p3, p4 = buf[:-2, 1:-1], buf[:-2, 2:], buf[1:-1, 2:]
    p5, p6, p7 = buf[2:, 2:], buf[2:, 1:-1], buf[2:, :-2]
    p8, p9 = buf[1:-1, :-2], buf[:-2, :-2]
    rounds = min(limit, 32_000_000 // (2 * h * w))
    reason = "work_budget" if rounds < limit else "iteration_limit"
    for i in range(1, rounds + 1):
        removed = 0
        for phase in range(2):
            c = (
                ((1 - p2) & (p3 | p4))
                + ((1 - p4) & (p5 | p6))
                + ((1 - p6) & (p7 | p8))
                + ((1 - p8) & (p9 | p2))
            )
            n1 = (p9 | p2) + (p3 | p4) + (p5 | p6) + (p7 | p8)
            n2 = (p2 | p3) + (p4 | p5) + (p6 | p7) + (p8 | p9)
            n = np.minimum(n1, n2)
            m = (
                ((p6 | p7 | (1 - p9)) & p8)
                if phase == 0
                else ((p2 | p3 | (1 - p5)) & p4)
            )
            erase = (center == 1) & (c == 1) & (n >= 2) & (n <= 3) & (m == 0)
            removed += np.count_nonzero(erase)
            center[erase] = 0
        if not removed:
            reason = "stable"
            break
    return center * 255, dict(
        iterations=i,
        effective_limit=rounds,
        converged=reason == "stable",
        stop_reason=reason,
        input_pixels=before,
        retained_pixels=int(center.sum()),
    )
