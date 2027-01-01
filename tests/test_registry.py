import inspect

import cv2
import numpy as np
import pytest

from engine import export, run, validate
from operators import FUNCS, OPS, PAIR_KEYS
from runtime import decode, png


def defaults(key):
    return {p["key"]: p["default"] for p in OPS[key]["params"]}


@pytest.mark.parametrize("key", OPS)
def test_registry(key):
    spec = OPS[key]
    assert spec["doc"].startswith("https://docs.opencv.org/")
    assert spec["source"] and spec["out"] and spec["desc"]
    assert hasattr(cv2, spec["fn"][4:])
    params = defaults(key)
    assert list(inspect.signature(FUNCS[key]).parameters) == [
        "a",
        *params,
        *(["template_image"] if spec["external"] else []),
    ]
    assert validate(key, params) == params
    for p in spec["params"]:
        assert p["hint"]
        invalid = [None, True, "unknown", float("nan"), float("inf")]
        if "min" in p and "max" in p:
            invalid.extend([p["min"] - p["step"], p["max"] + p["step"]])
        else:
            invalid.append(-1000)
        for v in invalid:
            with pytest.raises(ValueError):
                validate(key, {**params, p["key"]: v})
    with pytest.raises(ValueError):
        validate(key, {"bad": 1})


@pytest.mark.parametrize("key", OPS)
@pytest.mark.parametrize("shape", [(77, 131), (140, 167, 3)])
def test_pixels(key, shape):
    if key == "calibrated_lens":
        # Test both grayscale and BGR at the fixed demo camera resolution.
        shape = (480, 640, *shape[2:])
    a = np.random.default_rng(12).integers(256, size=shape, dtype=np.uint8)
    before = a.copy()
    ns = {"__name__": "test"}
    params = defaults(key)
    exec(export(key, params), ns)
    patch = a[1:14, 4:28] if OPS[key]["external"] else None
    if (key in PAIR_KEYS or key in ("mask_logic", "phase_shift")) and OPS[key][
        "external"
    ]:
        patch = a.copy()
    out = run(a, key, params, patch)
    assert np.array_equal(a, before)
    assert out.dtype == np.uint8 and out.ndim in (2, 3)
    if OPS[key]["out"] == "二值":
        assert not np.any((out != 0) & (out != 255))
    assert np.array_equal(out, ns["process"](a, patch))


def test_conversion():
    a = np.uint16([[[0, 257, 65535, 0], [514, 65535, 0, 65535]]])
    out, note = decode(png(a))
    assert "16 位" in note and "透明度" in note
    assert out.tolist() == [[[0, 1, 255], [2, 255, 0]]]
    assert decode(png(a[:, :, 0]))[0].shape == (1, 2)


def test_invalid():
    for bad in [b"", b"bad", b"x" * (12 * 1024**2 + 1)]:
        with pytest.raises(ValueError):
            decode(bad)
    for key, params in [
        ("gaussian", {"k": 6}),
        ("canny", {"high": 4}),
        ("crop", {"x": 99}),
        ("perspective", {"x1": 100}),
    ]:
        with pytest.raises(ValueError):
            run(np.zeros((128, 128), np.uint8), key, {**defaults(key), **params})
