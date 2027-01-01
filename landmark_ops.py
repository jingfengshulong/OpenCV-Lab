"""Three labelled landmark pairs map the current input to a reference canvas."""

import cv2
import numpy as np

from pair_math import affine_with_overlap, require_reference
from runtime import bounds
from standard_ops import GEO, choice, num, op


def landmark_fields():
    # Three hole centres on the built-in 720×500 flange and its clockwise rotation.
    for i, (x, y) in enumerate([(159, 226), (528, 176), (507, 336)], 1):
        for key, label, value, span in [
            ("x", "输入 X", x, 719),
            ("y", "输入 Y", y, 499),
            ("u", "参考 X", 499 - y, 499),
            ("v", "参考 Y", x, 719),
        ]:
            yield num(
                f"{key}{i}",
                f"{i} · {label} %",
                round(100 * value / span, 4),
                0,
                100,
                "按各自首末像素中心跨度定位，取最近整数像素，半格向上。",
                0.0001,
            )


@op(
    GEO,
    "三对点仿射配准",
    "getAffineTransform",
    "imgproc__transform",
    "手动指定三对同名点，输入映到参考图，边界填黑。默认点是支架旋转样例的三个孔心，换图请重新选点。两边的三点都要分散且不共线。",
    "参考图尺寸，保留输入通道",
    *landmark_fields(),
    choice(
        "interp",
        "插值",
        "线性",
        ["线性", "最近邻"],
        "灰度或彩色图可用线性，标签图建议最近邻。",
    ),
    external=True,
    source="本步输入与参考图，可不同尺寸",
)
def landmark_affine(
    a, x1, y1, u1, v1, x2, y2, u2, v2, x3, y3, u3, v3, interp, *, template_image=None
):
    ref = require_reference(template_image)

    def triangle(image, pairs, label):
        h, w = image.shape[:2]
        bounds(w, h)
        if min(w, h) < 2:
            raise ValueError(label + "宽高须至少为 2 像素")
        # Match the editor's 0.0001% integer ticks exactly, even at a half pixel.
        ticks = np.rint(np.asarray(pairs, dtype=np.float64) * 10000).astype(np.int64)
        pts = (ticks * [w - 1, h - 1] + 500000) // 1000000
        edges = np.roll(pts, -1, axis=0) - pts
        longest = np.linalg.norm(edges, axis=1).max()
        twice_area = abs(edges[0, 0] * edges[1, 1] - edges[0, 1] * edges[1, 0])
        if twice_area <= longest * max(0.5, longest * 0.001):
            raise ValueError(label + "三点重合、共线或过于接近直线，请拉开三点")
        return pts

    src = triangle(a, [(x1, y1), (x2, y2), (x3, y3)], "输入图")
    dst = triangle(ref, [(u1, v1), (u2, v2), (u3, v3)], "参考图")
    forward = cv2.getAffineTransform(src.astype(np.float32), dst.astype(np.float32))
    # Bound both expansion and inverse-map coordinates for fixed-point resampling.
    scales = np.linalg.svd(forward[:, :2], compute_uv=False)
    if scales[1] < 1 / 128 or scales[0] > 128:
        raise ValueError("仿射缩放过大或过小，请检查对应关系或先调整两图尺寸")
    errors = np.linalg.norm(src @ forward[:, :2].T + forward[:, 2] - dst, axis=1)
    h, w = ref.shape[:2]
    out, stats = affine_with_overlap(
        a, ref, forward, cv2.INTER_NEAREST if interp == "最近邻" else cv2.INTER_LINEAR
    )
    return out, dict(
        matrix=np.vstack((forward, [0.0, 0.0, 1.0])).tolist(),
        matrix_direction="input_to_reference",
        input_size=list(a.shape[1::-1]),
        reference_size=[w, h],
        input_points=src.tolist(),
        reference_points=dst.tolist(),
        residuals_px=errors.tolist(),
        rmse_px=float(np.sqrt(np.mean(errors**2))),
        mirrored=bool(np.linalg.det(forward[:, :2]) < 0),
        **stats,
    )
