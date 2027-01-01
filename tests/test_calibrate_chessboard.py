import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from calibrate_chessboard import fit_report, grid, main

ROOT = Path(__file__).resolve().parents[1]
K = np.array([[680.0, 0, 321.0], [0, 705.0, 239.0], [0, 0, 1.0]])
D = np.array([-0.12, 0.06, 0.002, -0.003, 0.01])
POSES = [
    ([0.28, -0.24, 0.12], [-3.5, -2.5, 17]),
    ([-0.29, 0.21, -0.08], [-3.0, -2.0, 19]),
    ([0.4, 0.15, 0.22], [-4.0, -2.4, 17]),
    ([-0.37, -0.21, -0.18], [-3.8, -2.0, 18]),
    ([0.16, 0.37, 0.08], [-3.8, -2.4, 16]),
    ([-0.12, -0.43, 0.19], [-3.3, -2.1, 19]),
    ([0.35, -0.32, -0.12], [-2.5, -2.8, 20]),
    ([-0.25, 0.39, 0.1], [-4.3, -2.5, 18]),
]


def points(r, t, d=D):
    return cv2.projectPoints(
        grid(9, 6).astype(np.float64),
        np.array(r, np.float64),
        np.array(t, np.float64),
        K,
        d,
    )[0].reshape(-1, 2)


def report(xy):
    return dict(
        op="chessboard_corners",
        input_wh=[640, 480],
        pattern_inner_cols_rows=[9, 6],
        expected_corners=54,
        detected_corners=54,
        found=True,
        status="ok",
        refinement="subpixel",
        corners_xy=xy.tolist(),
    )


def add(folder, name, detail, step="2"):
    sidecar = name + ".report.json"
    (folder / sidecar).write_text(json.dumps({step: detail}))
    return dict(input=name, status="ok", report=sidecar)


def manifest(folder, rows):
    p = folder / "manifest.jsonl"
    p.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return p


def test_known_camera_and_true_reprojection(tmp_path):
    rows = [
        add(tmp_path, f"view{i}.png", report(points(r, t)))
        for i, (r, t) in enumerate(POSES)
    ]
    rows.append(add(tmp_path, "duplicate.png", report(points(*POSES[0]))))
    incompatible = report(points(*POSES[1]))
    incompatible["input_wh"] = [641, 480]
    rows.append(add(tmp_path, "different.png", incompatible))
    invalid = report(points(*POSES[2]))
    invalid["detected_corners"] = 53
    rows.append(add(tmp_path, "partial.png", invalid))
    rows.append(dict(input="../escape", status="ok", report="../escape.report.json"))
    rows.append(
        dict(input="missing.png", status="ok", report="missing.png.report.json")
    )
    rows.append(
        dict(input="stale.png", status="skipped", report="stale.png.report.json")
    )
    rows.append(add(tmp_path, "wrong-step.png", report(points(*POSES[3])), step="1"))
    p = manifest(tmp_path, rows)
    dst = tmp_path / "calibration.json"
    assert (
        main([str(p), str(dst), "--step", "2", "--square-size", "25", "--unit", "mm"])
        == 0
    )
    result = json.loads(dst.read_text())
    np.testing.assert_allclose(result["camera_matrix"], K, atol=0.2)
    np.testing.assert_allclose(result["distortion_k1_k2_p1_p2_k3"], D, atol=0.003)
    assert result["rms_px"] < 0.001 and len(result["views"]) == len(POSES)
    assert result["square_size"] == 25 and result["square_unit"] == "mm"
    assert {v["reason"] for v in result["skipped"]} == {
        "duplicate_coordinates",
        "incompatible_size_or_pattern",
        "report_invalid",
        "report_missing",
        "not_run",
        "step_not_chessboard",
    }
    for record, (r, t) in zip(result["views"], POSES, strict=True):
        np.testing.assert_allclose(record["tvec"], np.array(t) * 25, atol=0.1)
        predicted = cv2.projectPoints(
            grid(9, 6).astype(np.float64) * 25,
            np.array(record["rvec"]),
            np.array(record["tvec"]),
            np.array(result["camera_matrix"]),
            np.array(result["distortion_k1_k2_p1_p2_k3"]),
        )[0].reshape(-1, 2)
        rms = np.sqrt(
            np.mean(np.sum((predicted - points(r, t).astype(np.float32)) ** 2, axis=1))
        )
        assert record["rms_px"] == pytest.approx(rms, abs=1e-8)
    assert result["recomputed_rms_px"] == pytest.approx(
        math.sqrt(np.mean([v["rms_px"] ** 2 for v in result["views"]])), abs=1e-12
    )
    before = dst.read_bytes()
    assert (
        main([str(p), str(dst), "--step", "2", "--square-size", "25", "--unit", "mm"])
        == 1
    )
    assert dst.read_bytes() == before


@pytest.mark.parametrize("mode", ["duplicates", "frontoparallel", "collinear"])
def test_degenerate_and_insufficient_fail_no_file(tmp_path, mode):
    rows = []
    for i in range(6):
        xy = (
            points(*POSES[0])
            if mode == "duplicates"
            else points([0, 0, 0.1 * i], [-3.5 + i * 0.1, -2.5, 17 + i], np.zeros(5))
        )
        if mode == "collinear":
            xy[:, 1] = 50
        rows.append(add(tmp_path, f"v{i}.png", report(xy)))
    p = manifest(tmp_path, rows)
    out = tmp_path / "no.json"
    assert (
        main([str(p), str(out), "--step", "2", "--square-size", "1", "--unit", "unit"])
        == 1
    )
    assert not out.exists()


def test_invalid_unit_size_step_and_manifest(tmp_path):
    p = tmp_path / "manifest.jsonl"
    p.write_text("{}\n")
    for step, size, unit in [
        (0, 1, "mm"),
        (2, float("nan"), "mm"),
        (2, 0, "mm"),
        (2, 1, "pixels"),
        (2, 1, "mm"),
    ]:
        with pytest.raises(ValueError):
            fit_report(p, step, size, unit)


def test_real_batch_reports_fixture(tmp_path):
    from sample import chessboard

    # Use an independent perspective-rendered board for each pose, no distortion,
    # then detect genuine corners via the real batch CLI.
    clean = chessboard()
    source, target = tmp_path / "images", tmp_path / "batch"
    source.mkdir()
    margin, s = 36, 48
    image_plane = np.float32(
        [
            [margin + s - 0.5, margin + s - 0.5],
            [margin + 9 * s - 0.5, margin + s - 0.5],
            [margin + 9 * s - 0.5, margin + 6 * s - 0.5],
            [margin + s - 0.5, margin + 6 * s - 0.5],
        ]
    )
    object_plane = np.float64([[0, 0, 0], [8, 0, 0], [8, 5, 0], [0, 5, 0]])
    for i, (r, t) in enumerate(POSES):
        dest = cv2.projectPoints(
            object_plane, np.float64(r), np.float64(t), K, np.zeros(5)
        )[0].reshape(-1, 2)
        warped = cv2.warpPerspective(
            clean,
            cv2.getPerspectiveTransform(image_plane, dest.astype(np.float32)),
            (640, 480),
            borderValue=(255, 255, 255),
        )
        cv2.imwrite(str(source / f"board{i}.png"), warped)
    recipe = tmp_path / "recipe.json"
    recipe.write_text(
        json.dumps(
            dict(
                version=1,
                steps=[
                    dict(
                        op="chessboard_corners",
                        enabled=True,
                        params=dict(cols=9, rows=6, refine="亚像素"),
                    )
                ],
            )
        )
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "batch.py"),
            str(recipe),
            str(source),
            str(target),
            "--reports",
        ],
        check=True,
        timeout=90,
    )
    result = fit_report(target / "manifest.jsonl", 1, 20, "mm")
    assert len(result["views"]) >= 5
    assert result["rms_px"] < 1.0
    np.testing.assert_allclose(
        np.array(result["camera_matrix"])[[0, 1], [0, 1]], K[[0, 1], [0, 1]], rtol=0.08
    )


@pytest.mark.parametrize("bad", ["rms", "distortion", "depth", "nonfinite"])
def test_invalid_fit_not_written(tmp_path, monkeypatch, bad):
    rows = [
        add(tmp_path, f"view{i}.png", report(points(r, t)))
        for i, (r, t) in enumerate(POSES)
    ]
    p = manifest(tmp_path, rows)
    rvecs = [np.float64(r).reshape(3, 1) for r, t in POSES]
    tvecs = [np.float64(t).reshape(3, 1) for r, t in POSES]
    d = D.copy()
    rms = 0.1
    if bad == "rms":
        rms = 6.0
    elif bad == "distortion":
        d[0] = 20
    elif bad == "depth":
        tvecs[0][2, 0] = -17
    else:
        rvecs[0][0, 0] = np.nan
    monkeypatch.setattr(
        cv2,
        "calibrateCamera",
        lambda *a, **kw: (rms, K.copy(), d.reshape(1, -1), rvecs, tvecs),
    )
    out = tmp_path / "bad-fit.json"
    assert (
        main([str(p), str(out), "--step", "2", "--square-size", "25", "--unit", "mm"])
        == 1
    )
    assert not out.exists()
