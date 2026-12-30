import base64
import json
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
