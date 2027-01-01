import cv2
import numpy as np
import pytest

from contour_fourier_ops import contour_spectrum, resample_closed_contour
from engine import run


def compare(a, b, **params):
    defaults = dict(
        level=127,
        side="亮前景",
        ref_level=127,
        ref_side="亮前景",
        samples="128",
        harmonics=16,
    )
    report = {}
    image = run(a, "contour_fourier_compare", defaults | params, b, report=report)
    return image, report


def test_exact_rectangle_resampling_skips_duplicate_vertices():
    c = np.array([[0, 0], [4, 0], [4, 0], [4, 2], [0, 2], [0, 0]])
    points, perimeter = resample_closed_contour(c, 6)
    np.testing.assert_array_equal(
        points, [[0, 0], [2, 0], [4, 0], [4, 2], [2, 2], [0, 2]]
    )
    assert perimeter == 12


@pytest.mark.parametrize("count", [64, 128, 256])
def test_independent_segment_and_fft_reference(count):
    polygon = np.float64([[0, 0], [23, 0], [30, 17], [8, 11], [-5, 7]])
    vertices = np.vstack([polygon, polygon[0]])
    segments = np.diff(vertices, axis=0)
    lengths = np.sqrt(np.sum(segments**2, axis=1))
    oracle = []
    for k in range(count):
        distance = k * lengths.sum() / count
        for i, length in enumerate(lengths):
            if distance <= length:
                oracle.append(vertices[i] + segments[i] * distance / length)
                break
            distance -= length
    samples, perimeter = resample_closed_contour(polygon, count)
    assert perimeter == pytest.approx(lengths.sum())
    np.testing.assert_allclose(samples, oracle, atol=1e-12)
    z = samples[:, 0] + 1j * samples[:, 1]
    ft = np.abs(np.fft.fft(z - z.mean()))
    expected = np.array(
        [np.hypot(ft[k], ft[-k]) if k != count // 2 else ft[k] for k in range(1, 33)]
    )
    np.testing.assert_allclose(
        contour_spectrum(samples, 32), expected / np.linalg.norm(ft[1:]), atol=1e-14
    )


def test_analytic_magnitude_invariance_and_nyquist():
    n = 64
    t = np.arange(n) * 2 * np.pi / n
    z = 4 * np.exp(1j * t) + 2 * np.exp(-2j * t) + 3 * np.exp(3j * t) + np.exp(32j * t)

    def asxy(value):
        return np.column_stack([value.real, value.imag])

    expected = np.zeros(32)
    expected[[0, 1, 2, -1]] = np.array([4, 2, 3, 1]) / np.sqrt(30)
    for v in [z, (2 + 8j) + 3 * z * np.exp(0.53j), z[::-1], z.conj(), np.roll(z, 11)]:
        np.testing.assert_allclose(contour_spectrum(asxy(v), 32), expected, atol=1e-13)
    assert np.sum(contour_spectrum(asxy(z), 4) ** 2) == pytest.approx(29 / 30)
    with pytest.raises(ValueError, match="非直流"):
        contour_spectrum(np.ones((64, 2)), 16)


def image(poly, shape, scale=1, shift=(0, 0)):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.int32(np.array(poly) * scale + shift)], 255)
    return mask


def test_raster_similarity_different_sizes_and_polarity():
    poly = [[0, 0], [55, 0], [55, 21], [21, 21], [21, 70], [0, 70]]
    a = image(poly, (98, 89), shift=(10, 10))
    variants = [
        image(poly, (120, 160), shift=(25, 20)),
        image(poly, (180, 155), scale=2, shift=(15, 11)),
        np.rot90(a).copy(),
        a[:, ::-1].copy(),
    ]
    for b in variants:
        out, r = compare(
            cv2.cvtColor(a, cv2.COLOR_GRAY2BGR),
            255 - b,
            ref_side="暗前景",
            samples="64",
            harmonics=32,
        )
        assert out.shape[2] == 3
        assert r["source"]["size"] == [89, 98]
        assert r["reference"]["size"] == list(b.shape[::-1])
        assert r["sample_count"] == 64 and r["descriptor_length"] == 32
        assert r["l2_distance"] < 0.025
        assert r["cosine_similarity"] > 0.999
        assert r["source"]["retained_energy_fraction"] == pytest.approx(1)
    b = image([[0, 0], [55, 0], [55, 70], [0, 70]], (98, 89), shift=(10, 10))
    _, other = compare(a, b)
    assert other["l2_distance"] > 0.1 and other["cosine_similarity"] < 0.995
    # Hole removal is explicit: only largest external contour survives.
    b = a.copy()
    cv2.circle(b, (20, 20), 5, 0, -1)
    _, hole = compare(a, b)
    assert hole["l2_distance"] == 0


def test_bad_silhouette_params_caps_and_preview():
    a = image([[0, 0], [30, 0], [30, 10], [0, 10]], (45, 65), shift=(3, 3))
    line = np.zeros_like(a)
    line[5, 2:32] = 255
    for b, msg in [
        (None, "参考图"),
        (np.zeros_like(a), "参考图分割后"),
        (np.full_like(a, 255), "参考图分割后"),
        (line, "轮廓退化"),
        (np.zeros((1001, 1500), np.uint8), "150 万"),
    ]:
        with pytest.raises(ValueError, match=msg):
            compare(a, b)
    with pytest.raises(ValueError):
        compare(a, a, samples="32")
    with pytest.raises(ValueError):
        compare(a, a, harmonics=36)
    b = image([[0, 0], [9, 0], [9, 300], [0, 300]], (2100, 15), shift=(0, 400))
    panel, r = compare(a, b)
    assert panel.shape[0] == 640 and panel.shape[1] <= 1282
    assert r["reference"]["touches_border"]
