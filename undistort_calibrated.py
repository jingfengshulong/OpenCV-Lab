"""Apply an explicit calibrated K/D model to one decoded image at identical size."""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from runtime import MAX_BYTES, bounds, decode, png
from summarize_batch import finite_float

MAX_CALIBRATION_BYTES = 2 * 1024**2


def read_bounded(path, limit):
    if not path.is_file():
        raise ValueError("输入须为普通文件")
    with path.open("rb") as f:
        data = f.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("输入为空或超过尺寸上限")
    return data


def load_calibration(path):
    data = json.loads(
        read_bounded(path, MAX_CALIBRATION_BYTES).decode("utf-8-sig"),
        parse_float=finite_float,
        parse_constant=finite_float,
    )
    return calibration_arrays(data, allow_metadata=True)


def calibration_arrays(data, *, allow_metadata=False):
    """Only the CLI reads a full report. Recipes contain no paths or view metadata."""
    if (
        type(data) is not dict
        or type(data.get("version")) is not int
        or data["version"] != 1
    ):
        raise ValueError("需要版本 1 的标定 JSON")
    if not allow_metadata and set(data) != {
        "version",
        "input_wh",
        "camera_matrix",
        "distortion_k1_k2_p1_p2_k3",
    }:
        raise ValueError("标定参数只允许版本、尺寸、相机矩阵和五个畸变系数")
    size = data.get("input_wh")
    if (
        type(size) is not list
        or len(size) != 2
        or any(type(v) is not int for v in size)
    ):
        raise ValueError("标定 input_wh 须为整数宽、高")
    w, h = size
    bounds(w, h)
    if w * h > 1_000_000:
        raise ValueError("标定图最多 100 万像素")
    matrix = data.get("camera_matrix")
    distortion = data.get("distortion_k1_k2_p1_p2_k3")
    if (
        type(matrix) is not list
        or len(matrix) != 3
        or any(type(row) is not list or len(row) != 3 for row in matrix)
    ):
        raise ValueError("camera_matrix 须为 3×3 数值矩阵")
    if type(distortion) is not list or len(distortion) != 5:
        raise ValueError("畸变系数须按 k1、k2、p1、p2、k3 顺序包含 5 项")
    if any(type(v) not in (int, float) for row in [*matrix, distortion] for v in row):
        raise ValueError("K/D 须为有限数值")
    try:
        k = np.array(matrix, np.float64)
        d = np.array(distortion, np.float64)
    except OverflowError as exc:
        raise ValueError("K/D 数值溢出") from exc
    if not np.isfinite(k).all() or not np.isfinite(d).all():
        raise ValueError("K/D 须为有限数值")
    if (
        k[0, 1] != 0
        or k[1, 0] != 0
        or not np.array_equal(k[2], [0, 0, 1])
        or not 0 <= k[0, 2] <= w - 1
        or not 0 <= k[1, 2] <= h - 1
        or not 0.05 * max(w, h)
        <= min(k[0, 0], k[1, 1])
        <= max(k[0, 0], k[1, 1])
        <= 100 * max(w, h)
        or np.max(np.abs(d)) > 10
    ):
        raise ValueError("K/D 超出标定工具的标准零错切模型或保守参数范围")
    return (w, h), k, d


def apply_model(a, size, k, d, border="black", interpolation="linear"):
    w, h = size
    if a.shape[:2] != (h, w):
        raise ValueError(
            f"图像尺寸与标定 input_wh 不一致（输入 {a.shape[1]}×{a.shape[0]}，标定 {w}×{h}），不能自动缩放内参"
        )
    if border not in ("black", "replicate") or interpolation not in (
        "linear",
        "nearest",
    ):
        raise ValueError("不支持的填充或插值方式")
    if np.count_nonzero(d) == 0:
        return a.copy(), w * h
    mx, my = cv2.initUndistortRectifyMap(k, d, None, k, (w, h), cv2.CV_32FC1)
    if (
        mx.shape != (h, w)
        or my.shape != (h, w)
        or not np.isfinite(mx).all()
        or not np.isfinite(my).all()
        or np.max(np.abs(mx)) > 32760
        or np.max(np.abs(my)) > 32760
    ):
        raise ValueError("畸变映射含非有限或超出 remap 安全范围的坐标")
    inside = int(
        np.count_nonzero((0 <= mx) & (mx <= w - 1) & (0 <= my) & (my <= h - 1))
    )
    if not inside:
        raise ValueError("畸变映射没有落在输入图范围内的采样中心")
    mode = cv2.BORDER_CONSTANT if border == "black" else cv2.BORDER_REPLICATE
    method = cv2.INTER_LINEAR if interpolation == "linear" else cv2.INTER_NEAREST
    return cv2.remap(a, mx, my, method, borderMode=mode), inside


def write_new_png(path, payload):
    with path.open("xb") as f:
        identity = os.fstat(f.fileno())
        try:
            f.write(payload)
            f.flush()
        except BaseException:
            f.close()
            if path.exists() and os.path.samestat(identity, path.lstat()):
                path.unlink()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="新 PNG，尺寸保持为标定尺寸")
    parser.add_argument("--border", choices=("black", "replicate"), default="black")
    parser.add_argument(
        "--interpolation", choices=("linear", "nearest"), default="linear"
    )
    args = parser.parse_args(argv)
    try:
        if args.output.suffix.lower() != ".png":
            raise ValueError("输出文件名须使用 .png")
        if os.path.lexists(args.output):
            raise FileExistsError("输出 PNG 已存在")
        size, k, d = load_calibration(args.calibration)
        image, note = decode(read_bounded(args.image, MAX_BYTES))
        out, inside = apply_model(image, size, k, d, args.border, args.interpolation)
        write_new_png(args.output, png(out))
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        print(f"校正未完成：{exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            dict(
                input_wh=list(size),
                camera_matrix=k.tolist(),
                distortion_k1_k2_p1_p2_k3=d.tolist(),
                sample_centers_inside=inside,
                sample_center_fraction=inside / (size[0] * size[1]),
                border=args.border,
                interpolation=args.interpolation,
                decode_note=note,
            ),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
