"""从本地真实照片合成已知视角，独立核验参考图坐标误差。"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine import run  # noqa: E402
from operators import OPS  # noqa: E402
from runtime import decode, gray  # noqa: E402


def verify(path):
    ref = decode(path.read_bytes())[0]
    h, w = ref.shape[:2]
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    destination = np.float32(
        [[0.09, 0.02], [0.95, 0.08], [0.90, 0.91], [0.05, 0.97]]
    ) * [w, h]
    expected = cv2.getPerspectiveTransform(corners, destination.astype(np.float32))
    tilted = cv2.warpPerspective(ref, expected, (w, h))
    src = cv2.convertScaleAbs(tilted, alpha=0.93, beta=16)
    before = cv2.absdiff(gray(src), gray(ref)).mean()
    params = {p["key"]: p["default"] for p in OPS["register_pair"]["params"]}
    print(path.name, w, h, "配准前灰度 MAE", round(before, 3))
    for method in ["SIFT", "ORB", "BRISK", "AKAZE"]:
        data = {}
        run(src, "register_pair", {**params, "method": method}, ref, report=data)
        restored = cv2.perspectiveTransform(
            destination[None], np.float64(data["matrix"])
        )[0]
        delta = np.linalg.norm(restored - corners, axis=1)
        print(
            method,
            f"内点 {data['inliers']}/{data['candidates']}  RMSE {data['rmse_px']:.3f} px  最大角点误差 {delta.max():.3f} px  灰度 MAE {data['mae_gray']:.3f}",
        )
        assert delta.max() < 5 and data["mae_gray"] < before, (
            "该照片未达到本实验的误差目标"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    verify(parser.parse_args().image)
