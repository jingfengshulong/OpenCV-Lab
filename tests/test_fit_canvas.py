import cv2
import numpy as np
import pytest

from engine import run


def apply(source, width, height, mode, interpolation="最近邻", fill=114):
    report = {}
    out = run(
        source,
        "fit_canvas",
        dict(
            width=width,
            height=height,
            mode=mode,
            interpolation=interpolation,
            fill=fill,
        ),
        report=report,
    )
    assert report["coordinate_system"] == "pixel_edges"
    assert report["input_wh"] == list(source.shape[:2][::-1])
    assert list(out.shape[:2][::-1]) == report["output_wh"] == [width, height]
    return out, report


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("portrait", [False, True])
def test_odd_padding_and_half_up_resize(channels, portrait):
    # 4×2 -> 5×2.5 rounds to 5×3; remaining 3 pixels split 1+2.
    a = np.arange(8 * channels, dtype=np.uint8).reshape(2, 4, channels)
    if channels == 1:
        a = a[:, :, 0]
    if portrait:
        a = a.swapaxes(0, 1).copy()
    w, h = (6, 5) if portrait else (5, 6)
    out, d = apply(a, w, h, "等比补边", fill=89)
    exp = np.full_like(out, 89)
    resized = cv2.resize(
        a, (3, 5) if portrait else (5, 3), interpolation=cv2.INTER_NEAREST
    )
    if portrait:
        exp[:, 1:4] = resized
    else:
        exp[1:4] = resized
    assert np.array_equal(out, exp)
    assert d["scale_xy"] == ([1.5, 1.25] if portrait else [1.25, 1.5])
    assert d["pad_ltrb"] == ([1, 0, 2, 0] if portrait else [0, 1, 0, 2])
    assert d["crop_ltrb"] == [0, 0, 0, 0] and d["offset_xy"] == d["pad_ltrb"][:2]


@pytest.mark.parametrize("portrait", [False, True])
def test_odd_center_crop(portrait):
    a = np.arange(14, dtype=np.uint8).reshape(2, 7)
    if portrait:
        a = a.T.copy()
    w, h = (2, 4) if portrait else (4, 2)
    out, d = apply(a, w, h, "等比裁切")
    assert np.array_equal(out, a[1:5] if portrait else a[:, 1:5])
    assert d["resized_wh"] == list(a.shape[::-1]) and d["scale_xy"] == [1, 1]
    assert d["crop_ltrb"] == ([0, 1, 0, 2] if portrait else [1, 0, 2, 0])
    assert d["offset_xy"] == ([0, -1] if portrait else [-1, 0])
    assert d["pad_ltrb"] == [0, 0, 0, 0]


@pytest.mark.parametrize(
    "method,flag",
    [
        ("最近邻", cv2.INTER_NEAREST),
        ("线性", cv2.INTER_LINEAR),
        ("区域", cv2.INTER_AREA),
        ("三次", cv2.INTER_CUBIC),
    ],
)
def test_stretch_preserves_channels_and_interpolation(method, flag):
    a = np.random.default_rng(83).integers(0, 256, (13, 9, 3), dtype=np.uint8)
    out, d = apply(a, 7, 18, "直接拉伸", method)
    assert np.array_equal(out, cv2.resize(a, (7, 18), interpolation=flag))
    assert d["scale_xy"] == [7 / 9, 18 / 13]
    assert d["pad_ltrb"] == d["crop_ltrb"] == [0, 0, 0, 0]


def test_thin_input_and_memory_guards(monkeypatch):
    a = np.arange(4096, dtype=np.uint8)[None, :]
    out, d = apply(a, 1, 3, "等比补边", fill=91)
    assert out[:, 0].tolist() == [91, 0, 91] and d["resized_wh"] == [1, 1]

    def no_resize(*args, **kwargs):
        pytest.fail("图像超限时不应分配中间图")

    monkeypatch.setattr(cv2, "resize", no_resize)
    with pytest.raises(ValueError, match="中间图"):
        apply(a, 1, 4096, "等比裁切")
    with pytest.raises(ValueError, match="4,194,304"):
        apply(a, 4096, 1025, "等比补边")
