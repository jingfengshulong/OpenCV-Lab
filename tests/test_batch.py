import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app
from operators import OPS
from runtime import png

ROOT = Path(__file__).resolve().parents[1]
client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


def execute(recipe, source, target, *args):
    return subprocess.run(
        [sys.executable, ROOT / "batch.py", recipe, source, target, *args],
        cwd=source.parent,
        capture_output=True,
    )


def read_report(target, name="manifest.jsonl"):
    return [
        json.loads(s) for s in (target / name).read_text(encoding="utf-8").splitlines()
    ]


def compare(raw, recipe, output, patch=None):
    body = {
        "token": client.post("/api/upload", content=raw).json()["token"],
        "recipe": json.loads(recipe.read_text(encoding="utf-8")),
    }
    if patch:
        body["template"] = client.post("/api/template", content=patch).json()["token"]
    r = client.post("/api/render", json=body)
    assert r.status_code == 200
    assert output.read_bytes() == base64.b64decode(
        r.json()["image"]["url"].split(",")[1]
    )


def test_three_inputs(tmp_path):
    source = tmp_path / "输入 图库"
    (source / "子目录").mkdir(parents=True)
    target = tmp_path / "结果"
    recipe = ROOT / "recipes" / "shape.json"
    rng = np.random.default_rng(9)
    images = {
        "同名.JPG": cv2.imencode(
            ".jpg", rng.integers(256, size=(93, 107, 3), dtype=np.uint8)
        )[1].tobytes(),
        "同名.png": png(rng.integers(256, size=(110, 130), dtype=np.uint8)),
        "子目录/透明.png": png(rng.integers(65536, size=(88, 99, 4), dtype=np.uint16)),
    }
    for name, data in images.items():
        (source / name).write_bytes(data)
    (source / "000损坏.png").write_bytes(b"not an image")
    (source / "忽略.txt").write_text("text")
    assert execute(recipe, source, target).returncode == 1
    rows = read_report(target)
    assert [r["status"] for r in rows] == ["error", "ok", "ok", "ok"]
    for name, data in images.items():
        assert (source / name).read_bytes() == data
        compare(data, recipe, target / (name + ".png"))
    assert "16 位" in rows[-1]["input_note"] and "透明度" in rows[-1]["input_note"]
    dest = target / "同名.JPG.png"
    dest.write_bytes(b"keep")
    assert execute(recipe, source, target).returncode == 1
    assert dest.read_bytes() == b"keep"
    assert read_report(target) == rows
    assert [r["status"] for r in read_report(target, "manifest-2.jsonl")] == [
        "error"
    ] + ["skipped"] * 3


def test_template(tmp_path):
    source = tmp_path / "原图"
    source.mkdir()
    target = tmp_path / "匹配"
    template = tmp_path / "独立模板.png"
    img = np.random.default_rng(87).integers(256, size=(78, 90), dtype=np.uint8)
    template.write_bytes(png(img[20:46, 20:60]))
    (source / "小.png").write_bytes(png(img[:10, :10]))
    (source / "正常.png").write_bytes(png(img))
    key = "external_match"
    spec = {
        "op": key,
        "enabled": True,
        "params": {p["key"]: p["default"] for p in OPS[key]["params"]},
    }
    recipe = tmp_path / "匹配.json"
    recipe.write_text(json.dumps({"version": 1, "steps": [spec]}), encoding="utf-8")
    assert execute(recipe, source, target).returncode == 2 and not target.exists()
    assert execute(recipe, source, target, "--template", template).returncode == 1
    assert [r["status"] for r in read_report(target)] == ["error", "ok"]
    compare(png(img), recipe, target / "正常.png.png", template.read_bytes())


@pytest.mark.parametrize("case", ["same", "child", "parent", "bad"])
def test_invalid(tmp_path, case):
    source = tmp_path / "src"
    source.mkdir()
    recipe = ROOT / "recipes" / "shape.json"
    target = {
        "same": source,
        "child": source / "new",
        "parent": tmp_path,
        "bad": tmp_path / "out",
    }[case]
    if case == "bad":
        recipe = tmp_path / "bad.json"
        recipe.write_text("{}")
    assert execute(recipe, source, target).returncode == 2
    assert not list(tmp_path.rglob("manifest*.jsonl"))


def test_sibling_output(tmp_path):
    source = tmp_path / "src"
    target = tmp_path / "out"
    source.mkdir()
    (source / "A.png").write_bytes(png(np.zeros((12, 12), np.uint8)))
    assert execute(ROOT / "recipes" / "shape.json", source, target).returncode == 0
    assert read_report(target)[0]["status"] == "ok"


def test_output_conflicts(tmp_path):
    source, target = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    target.mkdir()
    data = png(np.zeros((32, 32), np.uint8))
    for name in ("a", "b", "c", "z"):
        (source / f"{name}.png").write_bytes(data)
    try:
        (target / "a.png.png").symlink_to(source / "a.png")
        (target / "b.png.png").hardlink_to(source / "b.png")
    except OSError as exc:
        pytest.skip(f"环境不支持创建链接 {exc}")
    (target / "c.png.png").mkdir()
    assert execute(ROOT / "recipes/shape.json", source, target).returncode == 1
    rows = read_report(target)
    assert [r["status"] for r in rows] == ["error"] * 3 + ["ok"]
    assert all(f.read_bytes() == data for f in source.iterdir())
    assert (target / "a.png.png").is_symlink()
    assert (target / "b.png.png").samefile(source / "b.png")
    assert (target / "c.png.png").is_dir()


def test_linked_directories(tmp_path):
    source, target = tmp_path / "src", tmp_path / "out"
    (source / "nested").mkdir(parents=True)
    target.mkdir()
    recipe = ROOT / "recipes/shape.json"
    data = png(np.zeros((24, 24), np.uint8))
    (source / "nested" / "in.png").write_bytes(data)
    (target / "old.png").write_bytes(data)
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(source, target_is_directory=True)
        (source / "loop").symlink_to(target, target_is_directory=True)
        (source / "ref.png").symlink_to(target / "old.png")
        (target / "nested").symlink_to(source, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"环境不支持创建链接 {exc}")
    assert execute(recipe, source, alias / "out").returncode == 2
    assert not (source / "out").exists()
    assert execute(recipe, source, target).returncode == 1
    assert [(r["input"], r["status"]) for r in read_report(target)] == [
        ("nested/in.png", "error")
    ]
    assert not (source / "in.png.png").exists()


def test_case_sensitive_names(tmp_path):
    source, target = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    target.mkdir()
    (source / "A.png").write_bytes(png(np.zeros((24, 24), np.uint8)))
    existing = target / "a.png.png"
    existing.write_bytes(b"keep")
    collision = (target / "A.png.png").exists()
    assert execute(ROOT / "recipes/shape.json", source, target).returncode == 0
    assert read_report(target)[0]["status"] == ("skipped" if collision else "ok")
    assert existing.read_bytes() == b"keep"


def batch_recipe(path, steps):
    path.write_text(json.dumps({"version": 1, "steps": steps}), encoding="utf-8")
    return path


def step(op, *, enabled=True, **kw):
    return {
        "op": op,
        "enabled": enabled,
        "params": {**{p["key"]: p["default"] for p in OPS[op]["params"]}, **kw},
    }


def test_sidecars_reference_last_mask_and_full_size(tmp_path):
    source = tmp_path / "输入"
    (source / "分组").mkdir(parents=True)
    target = tmp_path / "结果"
    ref = np.zeros((49, 61), np.uint8)
    ref[10:31, 5:17] = 255
    template = tmp_path / "模板.png"
    template.write_bytes(png(ref))
    image = np.random.default_rng(18).integers(0, 256, (*ref.shape, 3), np.uint8)
    src = source / "分组" / "工件.png"
    src.write_bytes(png(image))
    (source / "bad.bmp").write_bytes(png(image[:8]))
    recipe = batch_recipe(
        tmp_path / "配方.json",
        [
            step("paint_mask", output="前景黑底"),
            step("mask_logic", combine="仅参考", edge=0, output="紧裁透明"),
            step("paint_mask", enabled=False),
        ],
    )
    args = ("--template", template, "--reports", "--masks")
    assert execute(recipe, source, target, *args).returncode == 1
    failure, row = read_report(target)
    assert failure["status"] == "error" and "第 2 步" in failure["reason"]
    assert all(not (target / failure[k]).exists() for k in ("output", "mask", "report"))
    assert row["status"] == "ok" and row["mask_step"] == 2
    assert row["shape"] == [21, 12, 4]
    for key, suffix in [
        ("output", ".png"),
        ("mask", ".mask.png"),
        ("report", ".report.json"),
    ]:
        assert row[key] == "分组/工件.png" + suffix
    decoded = cv2.imdecode(
        np.frombuffer((target / row["mask"]).read_bytes(), np.uint8), -1
    )
    assert np.array_equal(decoded, ref)
    report = json.loads((target / row["report"]).read_text(encoding="utf-8"))
    assert set(report) == {"1", "2"}
    assert report["2"]["bbox"] == [5, 10, 12, 21]
    assert report["2"]["mask_pixels"] == np.count_nonzero(ref)
    # Run the user's exported standalone command; compare all three outputs.
    response = client.post(
        "/api/render",
        json={
            "token": client.post("/api/upload", content=src.read_bytes()).json()[
                "token"
            ],
            "template": client.post(
                "/api/template", content=template.read_bytes()
            ).json()["token"],
            "recipe": json.loads(recipe.read_text(encoding="utf-8")),
        },
    )
    assert response.status_code == 200
    (tmp_path / "lab.py").write_text(response.json()["code"], encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "lab.py",
            src,
            "result.png",
            "--template",
            template,
            "--mask",
            "mask.png",
            "--report",
            "report.json",
        ],
        cwd=tmp_path,
        check=True,
    )
    for key, name in [("output", "result.png"), ("mask", "mask.png")]:
        assert (target / row[key]).read_bytes() == (tmp_path / name).read_bytes()
    assert json.loads((tmp_path / "report.json").read_text(encoding="utf-8")) == report
    assert execute(recipe, source, target, *args).returncode == 1
    assert read_report(target, "manifest-2.jsonl")[1]["status"] == "skipped"


def test_sidecars_without_mask_or_measurements(tmp_path):
    source, target = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    raw = png(np.zeros((8, 9), np.uint8))
    (source / "x.png").write_bytes(raw)
    recipe = batch_recipe(tmp_path / "r.json", [step("paint_mask", enabled=False)])
    assert execute(recipe, source, target, "--masks").returncode == 2
    assert not target.exists()
    assert execute(recipe, source, target, "--reports").returncode == 0
    (row,) = read_report(target)
    assert "mask" not in row and (target / row["output"]).read_bytes() == raw
    assert json.loads((target / row["report"]).read_text(encoding="utf-8")) == {}


@pytest.mark.parametrize("occupied", ["output", "mask", "report", "linked-report"])
def test_sidecars_partial_collision(tmp_path, occupied):
    source, target = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    target.mkdir()
    img = source / "x.png"
    raw = png(np.zeros((18, 18), np.uint8))
    img.write_bytes(raw)
    recipe = batch_recipe(tmp_path / "r.json", [step("paint_mask", output="二值掩码")])
    paths = {
        "output": target / "x.png.png",
        "mask": target / "x.png.mask.png",
        "report": target / "x.png.report.json",
    }
    if occupied == "linked-report":
        existing = paths["report"]
        try:
            existing.symlink_to(img)
        except OSError as exc:
            pytest.skip(f"环境不支持创建链接 {exc}")
    else:
        existing = paths[occupied]
        existing.write_bytes(b"keep")
    assert execute(recipe, source, target, "--reports", "--masks").returncode == 1
    (row,) = read_report(target)
    assert row["status"] == "error"
    assert all(not p.exists() for p in paths.values() if p != existing)
    assert existing.read_bytes() == (raw if occupied == "linked-report" else b"keep")
    assert img.read_bytes() == raw


def test_group_collision_during_exclusive_creation(tmp_path):
    from batch import write_new_group

    paths = {"output": Path("a.png"), "mask": Path("m.png")}
    (tmp_path / "m.png").write_bytes(b"other process")
    with pytest.raises(FileExistsError):
        write_new_group(tmp_path, paths, dict(output=b"output", mask=b"mask"))
    assert not (tmp_path / "a.png").exists()
    assert (tmp_path / "m.png").read_bytes() == b"other process"


@pytest.mark.skipif(os.name != "posix", reason="POSIX undecodable filenames")
def test_manifest_preserves_undecodable_names(tmp_path):
    source, target = tmp_path / "src", tmp_path / "dst"
    source.mkdir()
    name = os.fsdecode(b"raw_\xff.png")
    for n in (name, "z.png"):
        (source / n).write_bytes(png(np.zeros((8, 9), np.uint8)))
    recipe = batch_recipe(tmp_path / "r.json", [])
    assert execute(recipe, source, target, "--reports").returncode == 0
    rows = read_report(target)
    assert [(r["input"], r["status"]) for r in rows] == [(name, "ok"), ("z.png", "ok")]
    assert all((target / r["report"]).is_file() for r in rows)


def test_masks_only_before_resize(tmp_path):
    source, target = tmp_path / "src", tmp_path / "dst"
    source.mkdir()
    ref = np.zeros((50, 60), np.uint8)
    ref[4:23, 15:55] = 255
    template = tmp_path / "模板.png"
    template.write_bytes(png(ref))
    (source / "one.png").write_bytes(png(np.full_like(ref, 100)))
    recipe = batch_recipe(
        tmp_path / "r.json",
        [
            step("mask_logic", combine="仅参考", edge=0, output="前景黑底"),
            step("gaussian_pyramid", layers=1),
        ],
    )
    assert (
        execute(recipe, source, target, "--template", template, "--masks").returncode
        == 0
    )
    (row,) = read_report(target)
    assert row["status"] == "ok" and row["shape"] == [25, 30] and "report" not in row
    mask = cv2.imdecode(
        np.frombuffer((target / row["mask"]).read_bytes(), np.uint8), -1
    )
    assert np.array_equal(mask, ref)


def test_paired_dir_cli_reports_masks_and_csv(tmp_path):
    import csv

    source, refs, target = (tmp_path / d for d in ("预测", "标注", "结果"))
    recipe = batch_recipe(
        tmp_path / "r.json",
        [
            step(
                "paint_mask",
                output="二值掩码",
                marks=[[1, 0, [[0, 0], [4000, 0], [4000, 10000], [0, 10000]]]],
            ),
            step("mask_metrics"),
        ],
    )
    original = np.zeros((6, 8), np.uint8)
    left = original.copy()
    left[:, :4] = 255
    right = 255 - left
    for directory in (source, refs):
        for sub in ("A", "B"):
            (directory / sub).mkdir(parents=True)
    for name in ("A/工件.png", "B/工件.png", "0坏.png", "1缺.png", "2尺寸.png"):
        (source / name).write_bytes(png(original))
    for name, img in (
        ("A/工件.png", left),
        ("B/工件.png", right),
        ("1缺.jpg", left),
        ("多余.png", right),
        ("2尺寸.png", left[:3]),
    ):
        (refs / name).write_bytes(png(img))
    (refs / "0坏.png").write_bytes(b"bad")
    args = ("--template-dir", refs, "--masks", "--reports")
    assert execute(recipe, source, target, *args).returncode == 1
    rows = read_report(target)
    assert len(rows) == 5 and str(tmp_path) not in json.dumps(
        rows, ensure_ascii=False
    ).replace("\\\\", "\\")
    assert all(r["input"] == r["reference"] for r in rows)
    assert [r["status"] for r in rows] == ["error"] * 3 + ["ok"] * 2
    assert all(
        not (target / r[k]).exists()
        for r in rows[:3]
        for k in ("output", "mask", "report")
    )
    assert "解码" in rows[0]["reason"]
    assert "缺少" in rows[1]["reason"]
    assert "尺寸" in rows[2]["reason"]
    for row, truth, iou in zip(rows[3:], (left, right), (1.0, 0.0)):
        mask = cv2.imdecode(
            np.frombuffer((target / row["mask"]).read_bytes(), np.uint8), -1
        )
        assert np.array_equal(mask, left)
        m = json.loads((target / row["report"]).read_text(encoding="utf-8"))["2"]
        assert m["iou"] == iou
        assert m["tp"] == np.count_nonzero(mask & truth)
    csvpath = tmp_path / "out.csv"
    cmd = [
        sys.executable,
        ROOT / "summarize_batch.py",
        target / "manifest.jsonl",
        csvpath,
        "--metric",
        "2:iou",
    ]
    assert subprocess.run(cmd, capture_output=True).returncode == 1
    with csvpath.open(encoding="utf-8-sig", newline="") as f:
        csvrows = list(csv.DictReader(f))
    assert [(r["input"], r["value"]) for r in csvrows[-2:]] == [
        ("A/工件.png", "1.0"),
        ("B/工件.png", "0.0"),
    ]
    assert [r["state"] for r in csvrows[:3]] == ["not_run"] * 3
    sentinel = target / rows[-1]["output"]
    sentinel.write_bytes(b"keep")
    assert execute(recipe, source, target, *args).returncode == 1
    assert sentinel.read_bytes() == b"keep"
    assert [r["status"] for r in read_report(target, "manifest-2.jsonl")] == [
        "error"
    ] * 3 + ["skipped"] * 2


def test_invalid_paired_mode_preflight(tmp_path):
    from batch import batch

    source, refs, target = (tmp_path / d for d in ("src", "refs", "out"))
    source.mkdir()
    refs.mkdir()
    (source / "nested").mkdir()
    recipe = batch_recipe(tmp_path / "r.json", [step("mask_metrics")])
    assert (
        execute(
            recipe, source, target, "--template", refs / "a.png", "--template-dir", refs
        ).returncode
        == 2
    )
    for reference, out in (
        (source, target),
        (source / "nested", target),
        (refs, refs / "out"),
        (refs, refs),
        (tmp_path, target),
        (target, refs),
        (refs, tmp_path),
    ):
        with pytest.raises(ValueError):
            batch(recipe, source, out, template_dir=reference)
    batch_recipe(recipe, [step("mask_metrics", enabled=False)])
    assert execute(recipe, source, target, "--template-dir", refs).returncode == 2
    assert not target.exists() and not (refs / "out").exists()


def test_paired_reference_links_and_nonregular(tmp_path):
    from batch import paired_image

    source, refs, target, other = (
        tmp_path / d for d in ("src", "refs", "out", "other")
    )
    for d in (source / "sub", refs, target, other):
        d.mkdir(parents=True)
    raw = png(np.zeros((5, 8), np.uint8))
    for n in ("alias.png", "hard.png", "directory.png", "sub/x.png", "valid.png"):
        (source / n).write_bytes(raw)
    (other / "x.png").write_bytes(raw)
    (refs / "directory.png").mkdir()
    for n in ("hard.png", "valid.png"):
        (refs / n).write_bytes(raw)
    try:
        (refs / "sub").symlink_to(other, target_is_directory=True)
        (refs / "alias.png").symlink_to(other / "x.png")
        (target / "hard.png.png").hardlink_to(refs / "hard.png")
        (tmp_path / "ref-alias").symlink_to(refs, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"环境不支持创建链接 {exc}")
    if hasattr(os, "mkfifo"):
        (source / "fifo.png").write_bytes(raw)
        os.mkfifo(refs / "fifo.png")
    recipe = batch_recipe(tmp_path / "r.json", [step("mask_metrics")])
    assert (
        execute(
            recipe, source, target, "--template-dir", tmp_path / "ref-alias"
        ).returncode
        == 2
    )
    assert not list(target.glob("manifest*.jsonl"))
    assert execute(recipe, source, target, "--template-dir", refs).returncode == 1
    rows = read_report(target)
    assert len(rows) == 5 + hasattr(os, "mkfifo")
    assert all(
        r["status"] == ("ok" if r["input"] == "valid.png" else "error") for r in rows
    )
    assert (refs / "hard.png").read_bytes() == raw
    for relative in (Path("../other/x.png"), other / "x.png"):
        with pytest.raises(ValueError, match="相对路径"):
            paired_image(refs, relative)


def test_ssim_native_batch_reports_and_csv(tmp_path):
    import csv

    src, refs, dest = (tmp_path / d for d in ("src", "ref", "out"))
    for folder in (src, refs):
        folder.mkdir()
    names = ["constant.png", "identity.png"]
    a = np.full((5, 9), 126, np.uint8)
    for name, ref in zip(names, [np.zeros_like(a), a], strict=True):
        (src / name).write_bytes(png(a))
        (refs / name).write_bytes(png(ref))
    recipe = batch_recipe(tmp_path / "r.json", [step("ssim_map")])
    assert (
        execute(recipe, src, dest, "--template-dir", refs, "--reports").returncode == 0
    )
    csvpath = tmp_path / "scores.csv"
    subprocess.run(
        [
            sys.executable,
            ROOT / "summarize_batch.py",
            dest / "manifest.jsonl",
            csvpath,
            "--metric",
            "1:mean_ssim",
        ],
        check=True,
    )
    with csvpath.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["input"] for r in rows] == names
    assert [float(r["value"]) for r in rows] == pytest.approx(
        [2.55**2 / (126**2 + 2.55**2), 1]
    )
