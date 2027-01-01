"""Single-image point reports agree with native detectors, not descriptors."""

import cv2
import numpy as np
import pytest

from pair_ops import akaze, brisk, sift
from standard_ops import orb


def test_orb_native_overlay_bounded_response_ranking_and_determinism():
    a = np.random.default_rng(68).integers(0, 256, (240, 300, 3), np.uint8)
    params = dict(count=350, threshold=12, levels=5)
    native = cv2.ORB_create(nfeatures=350, nlevels=5, fastThreshold=12).detect(
        cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None
    )
    assert len(native) > 100
    expected = cv2.drawKeypoints(
        a, native, None, (255, 94, 30), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    output, data = orb(a, **params)
    np.testing.assert_array_equal(output, expected)
    assert data["count"] == data["detected_count"] == len(native)
    assert data["size"] == [300, 240]
    assert data["fields"] == [
        "x",
        "y",
        "size_px",
        "angle_deg",
        "response",
        "octave_raw",
    ]
    assert data["points"] == [
        [*p.pt, p.size, p.angle, p.response, p.octave]
        for p in sorted(native, key=lambda p: -p.response)[:100]
    ]
    assert orb(a, **params)[1] == data


def test_orb_empty_and_unknown_orientation(monkeypatch):
    img = np.full((96, 96), 127, np.uint8)
    out, empty = orb(img, 50, 20, 3)
    np.testing.assert_array_equal(out, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    assert empty["points"] == [] and empty["count"] == empty["detected_count"] == 0

    class Detector:
        def detect(self, *_):
            return [cv2.KeyPoint(45, 46, 7, -1, 0.125, 2)]

    monkeypatch.setattr(cv2, "ORB_create", lambda **_: Detector())
    assert orb(img, 50, 20, 3)[1]["points"] == [[45, 46, 7, None, 0.125, 2]]


@pytest.mark.parametrize("name", ["SIFT", "AKAZE", "BRISK"])
def test_existing_full_coordinate_reports_preserved(name):
    a = np.random.default_rng(11).integers(0, 256, (240, 320), np.uint8)
    count = 180
    func, native = {
        "SIFT": (lambda: sift(a, count, 0.04, 10, 3), cv2.SIFT_create(nfeatures=count)),
        "AKAZE": (lambda: akaze(a, count, 1, 4), cv2.AKAZE_create(threshold=0.0001)),
        "BRISK": (lambda: brisk(a, count, 30, 3), cv2.BRISK_create()),
    }[name]
    raw = native.detect(a, None)
    kept = sorted(raw, key=lambda p: -p.response)[:count]
    out, report = func()
    assert report["detected_count"] == len(raw)
    assert report["count"] == len(kept) > 100
    assert report["points"] == [
        [*p.pt, p.size, p.angle, p.response, p.octave] for p in kept
    ]
    np.testing.assert_array_equal(
        out,
        cv2.drawKeypoints(
            cv2.cvtColor(a, cv2.COLOR_GRAY2BGR),
            kept,
            None,
            (16, 176, 255),
            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        ),
    )
