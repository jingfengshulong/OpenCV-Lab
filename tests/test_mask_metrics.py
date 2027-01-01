"""掩码混淆矩阵的手算真值、空集合、阈值边界和严格同尺寸。"""

import cv2
import numpy as np
import pytest

from engine import run
from operators import OPS


def compare(a, ref, **edits):
    params = {p["key"]: p["default"] for p in OPS["mask_metrics"]["params"]}
    report = {}
    out = run(a, "mask_metrics", {**params, **edits}, ref, report=report)
    return out, report


def test_hand_count_with_equal_thresholds_and_opposed_polarities():
    a = np.uint8([[141, 141, 141, 140], [140, 140, 140, 140]])
    ref = np.uint8([[65, 65, 66, 65], [65, 66, 66, 66]])
    out, r = compare(
        cv2.cvtColor(a, cv2.COLOR_GRAY2BGR),
        ref,
        level=140,
        ref_level=65,
        ref_side="暗前景",
    )
    assert tuple(r[k] for k in ("tp", "fp", "fn", "tn")) == (2, 1, 2, 3)
    assert tuple(r[k] for k in ("iou", "dice", "precision", "recall")) == pytest.approx(
        (2 / 5, 4 / 7, 2 / 3, 1 / 2)
    )
    tp, fp, fn, tn = [118, 190, 55], [32, 140, 255], [235, 143, 49], [44, 40, 36]
    assert out.tolist() == [[tp, tp, fp, fn], [fn, tn, tn, tn]]


@pytest.mark.parametrize(
    ("a", "b", "scores"),
    [
        (0, 0, (None, None, None, None)),
        (0, 255, (0, 0, None, 0)),
        (255, 0, (0, 0, 0, None)),
        (255, 255, (1, 1, 1, 1)),
    ],
)
def test_empty_and_saturated(a, b, scores):
    _, r = compare(np.full((7, 12), a, np.uint8), np.full((7, 12), b, np.uint8))
    assert tuple(r[k] for k in ("iou", "dice", "precision", "recall")) == scores
    assert sum(r[k] for k in ("tp", "fp", "fn", "tn")) == 84


def test_rgb_luminance_and_predicted_dark():
    bgr = np.uint8([[[255, 0, 0], [0, 0, 255]]])  # 灰度 29、76
    _, r = compare(bgr, np.uint8([[255, 0]]), side="暗前景", level=29)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 0, 0, 1)


def test_ref_required_and_size_check_before_measurement():
    a = np.zeros((7, 12), np.uint8)
    with pytest.raises(ValueError, match="参考图"):
        compare(a, None)
    with pytest.raises(ValueError, match="尺寸不同"):
        compare(a, a.T)
