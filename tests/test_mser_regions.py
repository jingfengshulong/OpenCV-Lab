import cv2
import numpy as np
import pytest

from engine import run
from mser_ops import mser_regions


def nested():
    a = np.full((80, 100), 123, np.uint8)
    a[8:38, 20:50] = 10
    a[14:27, 26:39] = 70
    a[45:63, 56:84] = 230
    return a


@pytest.mark.parametrize(
    "settings", [(5, 12, 1024, 0.25, 64), (10, 175, 800, 0.12, 1), (3, 5, 12, 0.5, 2)]
)
@pytest.mark.parametrize("resize", [False, True])
def test_native_points_boxes_and_overlay(settings, resize):
    a = nested()
    if resize:
        a = cv2.resize(cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), (400, 320))
    before = a.copy()
    out, report = mser_regions(a, *settings)
    small = cv2.resize(a, (192, 154), interpolation=cv2.INTER_AREA) if resize else a
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if resize else small
    points, boxes = cv2.MSER_create(*settings[:4]).detectRegions(gray)
    expected = [
        {"pixels": len(p), "bbox_xywh": list(cv2.boundingRect(p))} for p in points
    ]
    assert [r["bbox_xywh"] for r in expected] == [list(b) for b in boxes]
    expected.sort(
        key=lambda r: (
            -r["pixels"],
            r["bbox_xywh"][1],
            r["bbox_xywh"][0],
            *r["bbox_xywh"][2:],
        )
    )
    assert report == {
        "input_wh": list(a.shape[1::-1]),
        "analysis_wh": list(gray.shape[1::-1]),
        "region_count": len(expected),
        "shown": min(len(expected), settings[-1]),
        "regions": expected[: settings[-1]],
    }
    canvas = small.copy() if resize else cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    for record in expected[: settings[-1]]:
        x, y, w, h = record["bbox_xywh"]
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), (0, 190, 255), 1)
    np.testing.assert_array_equal(canvas, out)
    np.testing.assert_array_equal(before, a)
    if settings[-1] == 64 and not resize:
        assert (
            len(expected) == 4 and len({tuple(r["bbox_xywh"]) for r in expected}) == 3
        )


def test_constant_no_regions_and_degenerate_sizes():
    constant = np.full((64, 64), 75, np.uint8)
    out, rep = mser_regions(constant, 5, 12, 100, 0.25, 12)
    assert rep["region_count"] == rep["shown"] == 0 and rep["regions"] == []
    assert np.all(out == 75)
    for shape in [(2, 2), (3, 1200)]:
        with pytest.raises(ValueError, match="至少为 3"):
            mser_regions(np.zeros(shape, np.uint8), 5, 3, 50, 0.25, 10)
    out, _ = mser_regions(np.zeros((3, 3), np.uint8), 5, 3, 10, 0.25, 1)
    assert out.shape == (3, 3, 3)


def test_reject_invalid_and_pathological(monkeypatch):
    with pytest.raises(ValueError, match="最小面积"):
        mser_regions(nested(), 5, 100, 12, 0.25, 2)
    with pytest.raises(ValueError, match="像素"):
        mser_regions(np.broadcast_to(np.uint8(0), (4096, 4096)), 5, 12, 100, 0.25, 2)
    with pytest.raises(ValueError):
        run(
            nested(),
            "mser_regions",
            {
                "delta": 0,
                "min_area": 12,
                "max_area": 64,
                "max_variation": 0.1,
                "show": 1,
            },
        )

    class Detector:
        def detectRegions(self, a):
            return range(4097), None

    monkeypatch.setattr(cv2, "MSER_create", lambda *args: Detector())
    with pytest.raises(ValueError, match="超过 4096"):
        mser_regions(nested(), 5, 3, 20, 0.25, 1)
