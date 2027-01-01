"""Native OpenCV camera-model undistortion with explicit assumed intrinsics."""

import cv2
import numpy as np

from runtime import bounds
from standard_ops import GEO, SAME, choice, num, op
from undistort_calibrated import apply_model, calibration_arrays


@op(
    GEO,
    "镜头校正 · 相机模型",
    "initUndistortRectifyMap",
    "calib3d",
    "用给定内参及 Brown–Conrady 径向、切向参数，从理想输出像素反查原始畸变图，尺寸不变。与单系数径向映射不同；这是手调模型，不从单图估计真实标定。限 150 万像素。",
    SAME,
    num(
        "focal",
        "焦距 / 图像长边",
        0.8,
        0.75,
        2,
        "假定方形像素，fx=fy=倍率×图像长边，主点为像素中心范围的中点。",
        0.05,
    ),
    num(
        "k1",
        "径向 k1",
        -0.2,
        -0.2,
        0.6,
        "归一化相机坐标的 r² 系数；常见负值对应桶形畸变输入。",
        0.01,
    ),
    num(
        "k2",
        "径向 k2",
        0.05,
        -0.05,
        0.3,
        "归一化相机坐标的 r⁴ 系数。此模型固定 k3=0。",
        0.01,
    ),
    num(
        "p1",
        "切向 p1",
        0.01,
        -0.025,
        0.025,
        "镜头偏心的切向畸变系数之一，不是像素平移。",
        0.005,
    ),
    num("p2", "切向 p2", -0.01, -0.025, 0.025, "与 p1 共同控制非径向变形。", 0.005),
    choice(
        "edge",
        "超界填充",
        "填黑",
        ["填黑", "复制"],
        "只改变超出原图的采样，不改变映射或相机参数。",
    ),
)
def lens_correct(a, focal, k1, k2, p1, p2, edge):
    h, w = a.shape[:2]
    bounds(w, h)
    if w * h > 1_500_000:
        raise ValueError("镜头校正最多 150 万像素，请先缩小图像")
    f = focal * max(w, h)
    k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]], np.float64)
    d = np.array([k1, k2, p1, p2, 0], np.float64)
    if not np.isfinite(k).all() or not np.isfinite(d).all() or f <= 0:
        raise ValueError("相机内参和畸变参数须有限，且焦距为正")
    if np.count_nonzero(d) == 0:
        out, inside = a.copy(), w * h
    else:
        mx, my = cv2.initUndistortRectifyMap(k, d, None, k, (w, h), cv2.CV_32FC1)
        if not np.isfinite(mx).all() or not np.isfinite(my).all():
            raise ValueError("畸变映射包含非有限坐标，请调整参数")
        inside = int(
            np.count_nonzero((mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1))
        )
        mode = cv2.BORDER_CONSTANT if edge == "填黑" else cv2.BORDER_REPLICATE
        out = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=mode)
    return out, {
        "input_wh": [w, h],
        "camera_matrix": k.tolist(),
        "distortion_k1_k2_p1_p2_k3": d.tolist(),
        "sample_centers_inside": inside,
        "sample_center_fraction": inside / (w * h),
    }


@op(
    GEO,
    "标定校正 · 完整 K/D",
    "initUndistortRectifyMap",
    "calib3d",
    "导入棋盘格标定 JSON，用原始内参和五系数校正。本步输入须与标定尺寸一致，最多 100 万像素。默认参数仅用于合成网格。",
    SAME,
    {
        "key": "calibration",
        "kind": "calibration",
        "label": "相机标定 JSON",
        "default": {
            "version": 1,
            "input_wh": [640, 480],
            "camera_matrix": [[512, 0, 319.5], [0, 512, 239.5], [0, 0, 1]],
            "distortion_k1_k2_p1_p2_k3": [-0.2, 0.05, 0.01, -0.01, 0],
        },
        "hint": "读取版本 1 的 input_wh、camera_matrix 和 distortion_k1_k2_p1_p2_k3。默认是 640×480 合成网格参数，不代表你的相机。",
    },
    choice(
        "border",
        "超界填充",
        "black",
        ["black", "replicate"],
        "black 填黑，replicate 复制最近边缘。",
    ),
    choice(
        "interpolation",
        "插值",
        "linear",
        ["linear", "nearest"],
        "linear 双线性。处理二值掩码可选 nearest 最近邻。",
    ),
)
def calibrated_lens(a, calibration, border, interpolation):
    size, k, d = calibration_arrays(calibration)
    out, inside = apply_model(a, size, k, d, border, interpolation)
    return out, {
        "input_wh": list(size),
        "camera_matrix": k.tolist(),
        "distortion_k1_k2_p1_p2_k3": d.tolist(),
        "sample_centers_inside": inside,
        "sample_center_fraction": inside / (size[0] * size[1]),
        "border": border,
        "interpolation": interpolation,
    }
