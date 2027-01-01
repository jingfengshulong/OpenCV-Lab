"""Deterministic descriptors, real OpenCV KNN and reverse BF (no detector variability)."""

import cv2
import numpy as np
import pytest

from pair_math import correspond


@pytest.mark.parametrize(
    "mode,ratio_counts,mutual_counts,both,ordered_indices",
    [
        ("比值", (2, 5), (None, None), None, [5, 4]),
        ("互检", (None, None), (3, 4), None, [0, 5, 2]),
        ("比值 + 互检", (2, 5), (3, 4), 1, [5]),
    ],
)
def test_filter_funnel(
    monkeypatch, mode, ratio_counts, mutual_counts, both, ordered_indices
):
    # Includes 0/0, positive ties, exact 2/4 and 1/2 at threshold .5,
    # and matches passing only one of the two independent checks.
    desc = [
        np.float32(row)[:, None] for row in ([0, 1, 4, 7, 10, 12, 2], [0, 0, 3, 5, 12])
    ]

    class Detector:
        def detect(self, g, mask):
            return [
                cv2.KeyPoint(float(i), 0, 1) for i in range(len(desc[int(g[0, 0])]))
            ]

        def compute(self, g, kp):
            return kp, desc[int(g[0, 0])]

    bf_constructor = cv2.BFMatcher
    calls = []

    class Matcher:
        def __init__(self, *args, **kwargs):
            self.bf = bf_constructor(*args, **kwargs)

        def knnMatch(self, *args, **kwargs):
            calls.append("knn")
            return self.bf.knnMatch(*args, **kwargs)

        def match(self, *args):
            calls.append("reverse")
            return self.bf.match(*args)

    monkeypatch.setattr(cv2, "SIFT_create", Detector)
    monkeypatch.setattr(cv2, "BFMatcher", Matcher)
    a = np.zeros((48, 48), np.uint8)
    _, d = correspond(a, a + 1, "SIFT", 10, mode, 0.5, "不估计", 3)
    assert d["keypoints"] == [7, 5] and d["knn_pairs"] == 7
    assert d["zero_second_distance"] == 1
    assert (d["ratio_pass"], d["ratio_reject"]) == ratio_counts
    assert (d["mutual_pass"], d["mutual_reject"]) == mutual_counts
    assert d["both_pass"] == both and d["candidates"] == len(ordered_indices)
    assert [m[0] for m in d["matches"]] == ordered_indices
    assert calls == (["knn"] if mode == "比值" else ["knn", "reverse"])
