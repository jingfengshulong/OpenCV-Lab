import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from test_calibrate_chessboard import POSES, add, manifest, points, report

from calibrate_chessboard import fit_report, write_new_json
from runtime import decode, png
from undistort_calibrated import load_calibration, main

K = np.array([[91.0, 0, 38.5], [0, 107.0, 30.25], [0, 0, 1.0]])
D = np.array([0.22, 0.08, 0.012, -0.018, 0.023])


def model(tmp_path, size=(101, 71), d=D, k=K, **updates):
    path = tmp_path / "model.json"
    path.write_text(
        json.dumps(
            dict(
                version=1,
                input_wh=list(size),
                camera_matrix=k.tolist(),
                distortion_k1_k2_p1_p2_k3=d.tolist(),
            )
            | updates
        )
    )
    return path


def run(m, source, target, *opts):
    return main([str(m), str(source), str(target), *opts])


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("border", ["black", "replicate"])
@pytest.mark.parametrize("interpolation", ["linear", "nearest"])
def test_matches_native_full_k_d(tmp_path, capsys, color, border, interpolation):
    h, w = 71, 101
    image = np.random.default_rng(6).integers(
        0, 256, (h, w, 3) if color else (h, w), dtype=np.uint8
    )
    source = tmp_path / "source.png"
    source.write_bytes(png(image))
    out = tmp_path / "out.png"
    assert (
        run(
            model(tmp_path),
            source,
            out,
            "--border",
            border,
            "--interpolation",
            interpolation,
        )
        == 0
    )
    info = json.loads(capsys.readouterr().out)
    mx, my = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_32FC1)
    expected = cv2.remap(
        image,
        mx,
        my,
        cv2.INTER_LINEAR if interpolation == "linear" else cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT if border == "black" else cv2.BORDER_REPLICATE,
    )
    actual, _ = decode(out.read_bytes())
    np.testing.assert_array_equal(actual, expected)
    assert (
        info["camera_matrix"] == K.tolist()
        and info["distortion_k1_k2_p1_p2_k3"] == D.tolist()
    )
    n = np.count_nonzero((0 <= mx) & (mx <= w - 1) & (0 <= my) & (my <= h - 1))
    assert info["sample_centers_inside"] == n
    assert 0 < info["sample_center_fraction"] < 1 and info[
        "sample_center_fraction"
    ] == pytest.approx(n / (w * h))


@pytest.mark.parametrize(
    "suffix,dtype,color",
    [
        (".png", np.uint8, False),
        (".jpg", np.uint8, True),
        (".tiff", np.uint16, True),
        (".png", np.uint16, False),
    ],
)
def test_identity_following_lab_decode_policy(tmp_path, capsys, suffix, dtype, color):
    rng = np.random.default_rng(2)
    a = rng.integers(
        0, np.iinfo(dtype).max + 1, (71, 101, 3) if color else (71, 101), dtype=dtype
    )
    source = tmp_path / ("source" + suffix)
    assert cv2.imwrite(str(source), a)
    expected, note = decode(source.read_bytes())
    out = tmp_path / "out.png"
    assert run(model(tmp_path, d=np.zeros(5)), source, out) == 0
    info = json.loads(capsys.readouterr().out)
    np.testing.assert_array_equal(decode(out.read_bytes())[0], expected)
    assert info["sample_center_fraction"] == 1 and info["decode_note"] == note


@pytest.mark.parametrize(
    "updates",
    [
        {"version": True},
        {"input_wh": [0, 71]},
        {"input_wh": [102, 71]},
        {"input_wh": [4096, 4096]},
        {"camera_matrix": [[1, 2], [3, 4]]},
        {"camera_matrix": [[90, 1, 38], [0, 100, 30], [0, 0, 1]]},
        {"camera_matrix": [[90, 0, 38], [0, 100, 30], [0, 0, 0]]},
        {"camera_matrix": [[float("nan"), 0, 38], [0, 100, 30], [0, 0, 1]]},
        {"camera_matrix": [[0, 0, 38], [0, 100, 30], [0, 0, 1]]},
        {"camera_matrix": [[90, 0, -1], [0, 100, 30], [0, 0, 1]]},
        {"distortion_k1_k2_p1_p2_k3": [0, 0, 0, 0]},
        {"distortion_k1_k2_p1_p2_k3": [0, 0, True, 0, 0]},
        {"distortion_k1_k2_p1_p2_k3": [11, 0, 0, 0, 0]},
        {"distortion_k1_k2_p1_p2_k3": [float("inf"), 0, 0, 0, 0]},
    ],
)
def test_bad_calibration_no_output(tmp_path, updates):
    m = model(tmp_path, **updates)
    source = tmp_path / "source.png"
    source.write_bytes(png(np.zeros((71, 101), np.uint8)))
    out = tmp_path / "out.png"
    assert run(m, source, out) == 1
    assert not out.exists()


def test_malformed_inputs_and_no_overwrite(tmp_path):
    m = model(tmp_path)
    source = tmp_path / "source.png"
    source.write_bytes(png(np.zeros((71, 101), np.uint8)))
    out = tmp_path / "out.png"
    out.write_bytes(b"keep")
    assert run(m, source, out) == 1 and out.read_bytes() == b"keep"
    assert run(m, source, source) == 1
    assert run(m, source, tmp_path / "out.jpg") == 1
    bad = tmp_path / "bad.gif"
    Image.new("L", (101, 71), 0).save(bad)
    assert run(m, bad, tmp_path / "bad.png") == 1
    assert not (tmp_path / "bad.png").exists()
    oversized = tmp_path / "large.json"
    oversized.write_bytes(b" " * (2 * 1024**2 + 1))
    assert run(oversized, source, tmp_path / "big.png") == 1
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not json")
    assert run(malformed, source, tmp_path / "badjson.png") == 1
    if hasattr(Path, "symlink_to"):
        link = tmp_path / "link.png"
        try:
            link.symlink_to(tmp_path / "missing")
        except OSError:
            return
        assert (
            run(m, source, link) == 1
            and link.is_symlink()
            and not (tmp_path / "missing").exists()
        )


@pytest.mark.parametrize("v", [np.nan, 32761, 1000])
def test_reject_invalid_or_no_inside_map(tmp_path, monkeypatch, v):
    m = model(tmp_path)
    source = tmp_path / "source.png"
    source.write_bytes(png(np.zeros((71, 101), np.uint8)))
    out = tmp_path / "out.png"
    monkeypatch.setattr(
        cv2,
        "initUndistortRectifyMap",
        lambda *args: (
            np.full((71, 101), v, np.float32),
            np.zeros((71, 101), np.float32),
        ),
    )
    assert run(m, source, out) == 1 and not out.exists()


def test_apply_actual_r106_calibrated_model(tmp_path, capsys):
    rows = [
        add(tmp_path, f"pose{i}.png", report(points(r, t)))
        for i, (r, t) in enumerate(POSES)
    ]
    calculated = fit_report(manifest(tmp_path, rows), 2, 25, "mm")
    path = tmp_path / "fit.json"
    write_new_json(path, calculated)
    size, k, d = load_calibration(path)
    assert size == (640, 480)
    assert k[0, 0] != pytest.approx(k[1, 1]) and k[0, 2] != pytest.approx(
        (size[0] - 1) / 2
    )
    a = np.zeros((480, 640), np.uint8)
    a[:, ::20] = 255
    a[::20, :] = 255
    source = tmp_path / "grid.png"
    source.write_bytes(png(a))
    out = tmp_path / "rectified.png"
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "undistort_calibrated.py"),
            str(path),
            str(source),
            str(out),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    info = json.loads(completed.stdout)
    assert (
        info["camera_matrix"] == calculated["camera_matrix"]
        and info["distortion_k1_k2_p1_p2_k3"] == calculated["distortion_k1_k2_p1_p2_k3"]
    )
    mx, my = cv2.initUndistortRectifyMap(k, d, None, k, size, cv2.CV_32FC1)
    np.testing.assert_array_equal(
        decode(out.read_bytes())[0], cv2.remap(a, mx, my, cv2.INTER_LINEAR)
    )
