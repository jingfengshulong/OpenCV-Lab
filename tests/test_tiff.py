"""TIFF pixel fidelity and explicitly rejected scientific layouts."""

import base64
import io
import json
import struct
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, TiffImagePlugin

from app import app
from operators import OPS
from runtime import MAX_BYTES, decode, png

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


def pillow_tiff(a, compression="raw", tags=None, **kwargs):
    stream = io.BytesIO()
    Image.fromarray(a).save(
        stream,
        format="TIFF",
        compression=compression,
        tiffinfo=tags if tags is not None else {},
        **kwargs,
    )
    return stream.getvalue()


def tiff16_rgb(rgb, endian):
    # Independent baseline TIFF with one raw interleaved strip, not a codec round trip.
    h, w = rgb.shape[:2]
    entries = []
    bits_offset = 8 + 2 + 10 * 12 + 4
    data_offset = bits_offset + 6
    for tag, typ, count, value in [
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 3, bits_offset),
        (259, 3, 1, 1),
        (262, 3, 1, 2),
        (273, 4, 1, data_offset),
        (277, 3, 1, 3),
        (278, 4, 1, h),
        (279, 4, 1, rgb.nbytes),
        (284, 3, 1, 1),
    ]:
        entries.append(
            struct.pack(endian + "HHI", tag, typ, count)
            + (
                struct.pack(endian + "H", value) + b"\0\0"
                if typ == 3 and count == 1
                else struct.pack(endian + "I", value)
            )
        )
    return (
        (b"II" if endian == "<" else b"MM")
        + struct.pack(endian + "HIH", 42, 8, len(entries))
        + b"".join(entries)
        + b"\0" * 4
        + struct.pack(endian + "HHH", 16, 16, 16)
        + rgb.astype(endian + "u2").tobytes()
    )


@pytest.mark.parametrize(
    "compression", ["raw", "tiff_lzw", "tiff_adobe_deflate", "packbits"]
)
@pytest.mark.parametrize("color", [False, True])
def test_8bit_lossless(compression, color):
    a = np.random.default_rng(16).integers(
        0, 256, (40, 31, 3) if color else (40, 31), np.uint8
    )
    expected = a[:, :, ::-1] if color else a
    out, note = decode(pillow_tiff(a, compression))
    np.testing.assert_array_equal(out, expected)
    assert note.startswith("uint8")


@pytest.mark.parametrize("endian", ["<", ">"])
def test_independent_16bit_rgb_and_gray(endian):
    vals = np.uint16(
        [[0, 128, 129, 256, 257, 32768, 65535], [65535, 4096, 129, 256, 0, 511, 513]]
    )
    rgb = np.stack([vals, np.flip(vals, 1), np.flip(vals, 0)], axis=2)
    out, note = decode(tiff16_rgb(rgb, endian))
    np.testing.assert_array_equal(out, np.rint(rgb[:, :, ::-1] / 257).astype(np.uint8))
    assert "16 位" in note
    raw = pillow_tiff(vals.astype(endian + "u2"))
    np.testing.assert_array_equal(decode(raw)[0], np.rint(vals / 257).astype(np.uint8))


def unsupported_cases():
    a = np.arange(30, dtype=np.uint8).reshape(5, 6)
    multi = pillow_tiff(a, save_all=True, append_images=[Image.fromarray(a)])
    # Pillow refuses to encode some unusual tags with compression; raw is deliberate.
    orient = TiffImagePlugin.ImageFileDirectory_v2()
    orient[274] = 3
    inverted = TiffImagePlugin.ImageFileDirectory_v2()
    inverted[262] = 0
    rgb_alpha = np.zeros((4, 5, 4), np.uint8)
    return [
        (multi, "单页"),
        (pillow_tiff(a, tags=orient), "方向"),
        (pillow_tiff(a, tags=inverted), "黑为零"),
        (pillow_tiff(rgb_alpha), "额外通道"),
        (pillow_tiff(a.astype(np.float32)), "8/16 位"),
        (cv2.imencode(".tif", a.astype(np.int16))[1].tobytes(), "无符号"),
        (pillow_tiff(np.zeros((1, 4097), np.uint8)), "宽高"),
    ]


@pytest.mark.parametrize("raw,needle", unsupported_cases())
def test_reject_before_opencv(raw, needle, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("TIFF rejected by metadata must not reach OpenCV")

    monkeypatch.setattr(cv2, "imdecode", forbidden)
    with pytest.raises(ValueError, match=needle):
        decode(raw)
    for endpoint in ("upload", "template"):
        answer = client.post("/api/" + endpoint, content=raw)
        assert answer.status_code == 400 and needle in answer.json()["error"]


def test_tiff_size_and_corrupt():
    with pytest.raises(ValueError, match="12 MiB"):
        decode(b"II*\0" + b"x" * MAX_BYTES)
    with pytest.raises(ValueError):
        decode(b"II*\0\xff\xff")
    large = pillow_tiff(np.zeros((1025, 4096), np.uint8), "tiff_lzw")
    with pytest.raises(ValueError, match="宽高"):
        decode(large)


def test_upload_reference_batch_and_standalone(tmp_path):
    rng = np.random.default_rng(1)
    a = rng.integers(0, 65536, (27, 34, 3), np.uint16)
    b = rng.integers(0, 65536, a.shape, np.uint16)
    aa, bb = [cv2.imencode(".tif", e)[1].tobytes() for e in (a, b)]
    keys = {
        "op": "pair_diff",
        "enabled": True,
        "params": {p["key"]: p["default"] for p in OPS["pair_diff"]["params"]},
    }
    recipe = {"version": 1, "steps": [keys]}

    def upload(endpoint, raw, original):
        ans = client.post("/api/" + endpoint, content=raw).json()
        assert "16 位" in ans["note"]
        data = base64.b64decode(ans["image"]["url"].split(",")[1])
        assert data == png(np.rint(original / 257).astype(np.uint8))
        return ans["token"]

    tok, ref = upload("upload", aa, a), upload("template", bb, b)
    web = client.post(
        "/api/render", json={"token": tok, "template": ref, "recipe": recipe}
    )
    assert web.status_code == 200
    data = web.json()
    expected = base64.b64decode(data["image"]["url"].split(",")[1])
    report = {"1": data["details"][0]["report"]}
    src, refs = tmp_path / "source", tmp_path / "references"
    src.mkdir()
    refs.mkdir()
    for name in ("relative.TIF", "other.tiff"):
        (src / name).write_bytes(aa)
        (refs / name).write_bytes(bb)
    (src / "ignored.txt").write_bytes(aa)
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "batch.py"),
            "recipe.json",
            "source",
            "result",
            "--template-dir",
            "references",
            "--reports",
        ],
        cwd=tmp_path,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    for name in ("relative.TIF", "other.tiff"):
        assert (tmp_path / "result" / (name + ".png")).read_bytes() == expected
        assert (
            json.loads((tmp_path / "result" / (name + ".report.json")).read_text())
            == report
        )
    assert not (tmp_path / "result" / "ignored.txt.png").exists()
    (tmp_path / "lab.py").write_text(data["code"])
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "lab.py",
            "source/relative.TIF",
            "out.png",
            "--template",
            "references/relative.TIF",
            "--report",
            "out.json",
        ],
        cwd=tmp_path,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out.png").read_bytes() == expected
    assert json.loads((tmp_path / "out.json").read_text()) == report


@pytest.mark.parametrize(
    "compression", ["raw", "tiff_lzw", "tiff_adobe_deflate", "packbits"]
)
def test_16bit_gray_compression(compression):
    a = np.random.default_rng(17).integers(0, 65536, (31, 55), np.uint16)
    np.testing.assert_array_equal(
        decode(pillow_tiff(a, compression))[0], np.rint(a / 257).astype(np.uint8)
    )


@pytest.mark.parametrize("mode", ["wrong_dtype", "wrong_channels", "cv_error"])
def test_reject_even_if_codec_converts_unsupported_shape_or_depth(mode, monkeypatch):
    a = np.arange(35, dtype=np.uint16).reshape(5, 7)
    raw = pillow_tiff(a)

    def bad_decode(*args, **kwargs):
        if mode == "cv_error":
            raise cv2.error("cannot decode")
        if mode == "wrong_dtype":
            return a.astype(np.uint8)
        return np.repeat(a[:, :, None], 3, axis=2)

    monkeypatch.setattr(cv2, "imdecode", bad_decode)
    with pytest.raises(ValueError, match="解码"):
        decode(raw)
    assert client.post("/api/upload", content=raw).status_code == 400


def test_reject_subifd_before_native_decode(monkeypatch):
    a = np.arange(35, dtype=np.uint8).reshape(5, 7)
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[330] = (8,)
    raw = pillow_tiff(a, tags=tags)

    def forbidden(*args, **kwargs):
        pytest.fail("SubIFD must not reach native decoder")

    monkeypatch.setattr(cv2, "imdecode", forbidden)
    with pytest.raises(ValueError, match="金字塔"):
        decode(raw)
