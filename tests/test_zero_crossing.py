import cv2
import numpy as np
import pytest

from engine import run


def measure(a, **updates):
    r = {}
    out = run(
        a,
        "zero_crossing",
        dict(sigma=1.2, threshold=12, neighbors="水平/垂直") | updates,
        report=r,
    )
    assert out.dtype == np.uint8
    assert r["edge_pixels"] == np.count_nonzero(out)
    assert set(np.unique(out)) <= {0, 255}
    return out, r


@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("color", [True, False])
def test_step_edge_locations(vertical, color):
    a = np.full((64, 80), 20, np.uint8)
    a[:, 40:] = 220
    if not vertical:
        a = a.T.copy()
    if color:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    out, r = measure(a)
    if not vertical:
        out = out.T
    assert np.count_nonzero(out) == 64
    assert np.all(np.any(out[:, 39:41], axis=1))
    assert r["positive_pixels"] > 0 and r["negative_pixels"] > 0
    # Contrast inversion leaves position unchanged to within the same 1-pixel tie.
    inverted, _ = measure(255 - a)
    assert np.count_nonzero(inverted) == 64
    high, _ = measure(a, threshold=1020)
    assert not high.any()


@pytest.mark.parametrize("shape", [(30, 40), (1, 7), (7, 1), (1, 1)])
@pytest.mark.parametrize("sigma", [0.3, 5.0])
def test_flat_never_an_edge(shape, sigma):
    a = np.full(shape, 255, np.uint8)
    out, r = measure(a, sigma=sigma, threshold=0, neighbors="含对角线")
    assert not out.any() and r["positive_pixels"] == r["negative_pixels"] == 0


def test_diagonal_and_smoothing():
    y, x = np.mgrid[:80, :90]
    a = np.uint8(np.where(x >= y + 4, 200, 30))
    four, _ = measure(a)
    eight, _ = measure(a, neighbors="含对角线")
    assert np.count_nonzero(four) > 60
    assert np.all(eight[four != 0] == 255)
    for yy, xx in zip(*np.where(eight), strict=True):
        if 5 < yy < 75:
            assert abs(xx - yy - 4) <= 1
    _, sharp = measure(a, sigma=0.3)
    _, smooth = measure(a, sigma=3.0)
    assert sharp["max_abs_response"] > smooth["max_abs_response"]


def test_exact_zero_tie_plateau_and_no_wrap(monkeypatch):
    native = np.array([[8, -8, 0, 6, 0, 0, -8, -9]], np.float32)
    a = np.zeros(native.shape, np.uint8)
    monkeypatch.setattr(cv2, "Laplacian", lambda *args, **kwargs: native.copy())
    out, r = measure(a, threshold=10)
    np.testing.assert_array_equal(out[0], [255, 0, 255, 0, 0, 0, 0, 0])
    assert r["positive_pixels"] == 2 and r["negative_pixels"] == 3
    out, _ = measure(a, threshold=17)
    assert not out.any()


def test_diagonal_only_crossing_and_caps(monkeypatch):
    native = np.array([[8, 0], [0, -4]], np.float32)
    monkeypatch.setattr(cv2, "Laplacian", lambda *args, **kwargs: native.copy())
    a = np.zeros(native.shape, np.uint8)
    four, _ = measure(a, threshold=12)
    eight, _ = measure(a, threshold=12, neighbors="含对角线")
    assert not four.any() and eight[1, 1] == 255 and eight.sum() == 255
    with pytest.raises(ValueError, match="150 万"):
        measure(np.broadcast_to(np.uint8(0), (1501, 1000)))
    with pytest.raises(ValueError):
        measure(a, sigma=0)
