"""最大外轮廓匹配：独立坐标真值、分割失败与不同尺寸/极性的对照。"""

import cv2
import numpy as np
import pytest

from engine import run


def fixture():
    image = np.full((52, 85), 22, np.uint8)
    poly = np.int32([[8, 9], [63, 9], [63, 23], [34, 23], [34, 41], [8, 41]])
    return cv2.fillPoly(image, [poly], 200), poly


def compare(a, b, **edits):
    p = dict(level=90, side="亮前景", ref_level=90, ref_side="暗前景", method="I1")
    info = {}
    result = run(a, "shape_compare", {**p, **edits}, template_image=b, report=info)
    return result, info


@pytest.mark.parametrize("method", ["I1", "I2", "I3"])
def test_rotated_opposite_polarity_with_holes_and_specks(method):
    a, _ = fixture()
    a[12:19, 12:19] = 22  # 内孔不应改变最大外轮廓
    b = np.pad(255 - np.rot90(a), ((5, 19), (4, 10)), constant_values=233)
    b[3:6, 1:4] = 55  # 附加小物体不应参与度量
    a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    out, info = compare(a, b, method=method)
    assert info["distance"] == pytest.approx(0.0, abs=1e-12)
    assert info["method"] == method
    assert info["source"]["size"] == [85, 52]
    assert info["source"]["bbox"] == [8, 9, 56, 33]
    assert info["reference"]["size"] == [66, 109]
    assert info["reference"]["bbox"] == [13, 26, 33, 56]
    assert info["source"]["area_px2"] == info["reference"]["area_px2"]
    assert (
        not info["source"]["touches_border"] and not info["reference"]["touches_border"]
    )
    assert out.shape == (109, 153, 3) and np.all(out[:, 85:87] == 30)


@pytest.mark.parametrize("method", ["I1", "I2", "I3"])
def test_distinct_shapes_match_native_ground_truth(method):
    a, _ = fixture()
    b = np.full((85, 113), 160, np.uint8)
    cv2.rectangle(b, (0, 4), (18, 60), 90, -1)
    # 原始参考图灰度正好等于阈值，也应入选暗前景。
    c1 = cv2.findContours(np.uint8(a > 90), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[
        0
    ][0]
    c2 = np.int32([[0, 4], [18, 4], [18, 60], [0, 60]])
    expected = cv2.matchShapes(c1, c2, getattr(cv2, "CONTOURS_MATCH_" + method), 0)
    _, info = compare(a, b, method=method)
    assert info["distance"] > 0 and info["distance"] == pytest.approx(expected)
    assert info["reference"]["touches_border"]
    assert info["reference"]["area_px2"] == 18 * 56
    assert np.allclose(info["reference"]["hu"], cv2.HuMoments(cv2.moments(c2)).ravel())


@pytest.mark.parametrize("value", [0, 255])
def test_blank_inputs_and_reference(value):
    a, _ = fixture()
    blank = np.full_like(a, value)
    with pytest.raises(ValueError, match="输入图分割后"):
        compare(blank, a)
    with pytest.raises(ValueError, match="参考图分割后"):
        compare(a, blank)


def test_degenerate_and_oversize():
    a, _ = fixture()
    line = np.full_like(a, 255)
    line[2, 1:30] = 0
    with pytest.raises(ValueError, match="参考图轮廓退化"):
        compare(a, line)
    with pytest.raises(ValueError, match="参考图超过"):
        compare(a, np.zeros((1001, 1500), np.uint8))


def test_very_wide_inputs_bound_preview_not_measurements():
    a = np.zeros((30, 1200), np.uint8)
    cv2.rectangle(a, (250, 3), (900, 19), 200, -1)
    out, info = compare(a, 255 - a.T)
    assert out.shape == (640, 640 + 2 + 16, 3)
    assert info["source"]["bbox"] == [250, 3, 651, 17]
    assert info["source"]["area_px2"] == 10400
