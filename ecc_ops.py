"""同尺寸双图的小位移灰度强度配准；原通道输出，报告使用正向矩阵。"""

import cv2
import numpy as np

from pair_math import affine_with_overlap, same_grid
from runtime import gray
from standard_ops import choice, num, op


@op(
    "特征与轮廓",
    "灰度强度配准 ECC",
    "findTransformECC",
    "video__track",
    "从单位矩阵迭代，以同一场景的小位移为前提；按灰度求解，保留本步输入通道，用双线性插值及黑边映到参考坐标。不是大位移搜索。",
    "参考图坐标系，保留输入通道",
    choice(
        "motion",
        "运动模型",
        "刚体",
        ["平移", "刚体", "仿射"],
        "刚体允许旋转和平移；仿射还允许缩放和剪切。",
    ),
    num("iterations", "迭代上限", 50, 1, 100, "最多迭代次数，不保证全局最优。"),
    num(
        "precision",
        "停止精度指数",
        5,
        2,
        7,
        "相邻相关系数变化阈值 ε = 10 的负指数次方。",
    ),
    num(
        "gauss",
        "ECC 高斯核边长",
        5,
        1,
        9,
        "单位为像素；OpenCV 在迭代中使用此核，1 表示不平滑。",
        2,
    ),
    external=True,
    source="同尺寸、初始位置相近、两个方向均有纹理的双图",
)
def ecc_align(a, motion, iterations, precision, gauss, *, template_image=None):
    ref = same_grid(a, template_image)
    h, w = a.shape[:2]
    if min(h, w) < 32 or h * w > 1_000_000 or max(h, w) >= 32767:
        raise ValueError(
            "ECC 短边至少 32 像素、长边小于 32767 像素，每图最多 100 万像素；请显式缩放两图"
        )
    src_gray, ref_gray = gray(a), gray(ref)
    for g in (src_gray, ref_gray):
        # Check observability only: never feed these derivatives into the solver.
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
        xy = np.mean(gx * gy)
        gram = [[np.mean(gx * gx), xy], [xy, np.mean(gy * gy)]]
        if np.linalg.eigvalsh(gram)[0] < 0.25:
            raise ValueError(
                "ECC 有效二维纹理不足（平坦、低对比或单向条纹），不能稳定估计变换"
            )
    model = {
        "平移": cv2.MOTION_TRANSLATION,
        "刚体": cv2.MOTION_EUCLIDEAN,
        "仿射": cv2.MOTION_AFFINE,
    }[motion]
    epsilon = 10.0**-precision
    try:
        score, backward = cv2.findTransformECC(
            ref_gray,
            src_gray,
            np.eye(2, 3, dtype=np.float32),
            model,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, iterations, epsilon),
            None,
            gauss,
        )
    except cv2.error as exc:
        if exc.code != cv2.Error.StsNoConv:
            raise
        raise ValueError(
            "ECC 未收敛；请检查重叠、纹理和初始错位，或先做特征配准"
        ) from exc
    if (
        not np.isfinite(score)
        or not np.isfinite(backward).all()
        or abs(np.linalg.det(backward[:, :2])) < 1e-7
    ):
        raise ValueError("ECC 返回非有限结果或退化变换，不能输出配准图")
    forward = cv2.invertAffineTransform(backward.astype(np.float64))
    aligned, stats = affine_with_overlap(
        a, ref, backward, cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    return aligned, dict(
        matrix=np.vstack((forward, [0.0, 0.0, 1.0])).tolist(),
        matrix_direction="input_to_reference",
        ecc=float(score),
        epsilon=epsilon,
        **stats,
    )
