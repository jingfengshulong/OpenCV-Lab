import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import benchmark_recipe as bench
from engine import pipeline, script, validate_recipe
from runtime import png

ROOT = Path(__file__).resolve().parents[1]


def step(op, enabled=True, **params):
    return dict(op=op, enabled=enabled, params=params)


def make_recipe(path, steps):
    path.write_text(json.dumps(dict(version=1, steps=steps)))
    return path


def test_stats_nearest_rank_and_median():
    s = bench.stats([20.0, 1.0, 3.0, 2.0])
    assert s == dict(
        samples_ms=[20.0, 1.0, 3.0, 2.0],
        median_ms=2.5,
        p95_ms=20.0,
        min_ms=1.0,
        max_ms=20.0,
    )
    assert bench.stats(list(range(1, 21)))["p95_ms"] == 19
    with pytest.raises(ValueError):
        bench.stats([float("nan")])


def test_exact_repeat_count_warmup_exclusion_and_disabled(monkeypatch):
    source = np.zeros((2, 3), np.uint8)
    ref = np.ones_like(source)
    steps = [step("invert"), step("invert", False)]
    calls = []

    def fake(a, steps_arg, template_image=None, preview_cache="wrong"):
        assert steps_arg == steps and preview_cache is None
        assert not np.shares_memory(a, source) and not np.shares_memory(
            template_image, ref
        )
        assert not a.any() and np.all(template_image == 1)
        a[:] = 17
        template_image[:] = 0
        calls.append(1)
        meta = dict(w=3, h=2, channels=1)
        return (
            a,
            [
                dict(input=meta, **meta, ms=float(len(calls))),
                dict(input=meta, **meta, ms=100.0),
            ],
            None,
        )

    monkeypatch.setattr(bench, "pipeline", fake)
    # Three clock readings per run. Warmup compute=20ms, encode=10ms;
    # measured compute 3,5,7ms and encode 1,2,3ms.
    ticks = iter([0, 20, 30, 40, 43, 44, 50, 55, 57, 60, 67, 70])
    result = bench.measure_runs(
        source, steps, ref, 1, 3, clock=lambda: next(ticks) * 1_000_000
    )
    assert len(calls) == 4 and not source.any() and np.all(ref == 1)
    assert result["compute_ms"]["samples_ms"] == [3, 5, 7]
    assert result["encode_png_ms"]["samples_ms"] == [1, 2, 3]
    assert result["compute_plus_encode_ms"]["samples_ms"] == [4, 7, 10]
    assert (
        result["compute_ms"]["median_ms"] == 5 and result["compute_ms"]["p95_ms"] == 7
    )
    assert result["steps"][0]["timing_ms"]["samples_ms"] == [2, 3, 4]
    assert result["steps"][1]["timing_ms"] is None


def test_output_drift_fails_without_hidden_reruns(monkeypatch):
    source = np.zeros((2, 3), np.uint8)
    calls = []

    def drift(a, steps, **kw):
        calls.append(1)
        a[:] = len(calls)
        meta = dict(w=3, h=2, channels=1)
        return a, [dict(input=meta, **meta, ms=1.0)], None

    monkeypatch.setattr(bench, "pipeline", drift)
    with pytest.raises(ValueError, match="不一致"):
        bench.measure_runs(source, [step("invert")], None, 0, 3)
    assert len(calls) == 2


def test_real_pipeline_ref_crop_disabled_and_subprocess(tmp_path):
    y, x = np.mgrid[:40, :60]
    a = np.stack((np.uint8(x * 3), np.uint8(y * 4), np.uint8((x + y) * 2)), axis=-1)
    ref = np.uint8(np.indices((40, 30))[1] >= 10) * 255
    source, patch = tmp_path / "source.png", tmp_path / "ref.png"
    source.write_bytes(png(a))
    patch.write_bytes(png(ref))
    steps = [
        step("crop", x=0, y=0, width=50, height=100),
        step("invert", False),
        step(
            "mask_logic",
            marks=[],
            threshold=127,
            combine="仅参考",
            edge=0,
            invert="正常",
            output="前景黑底",
        ),
        step("grayscale"),
    ]
    recipe = make_recipe(tmp_path / "recipe.json", steps)
    result_path = tmp_path / "timings.json"
    cmd = [
        sys.executable,
        str(ROOT / "benchmark_recipe.py"),
        str(recipe),
        str(source),
        "--template",
        str(patch),
        "--warmup",
        "1",
        "--repeats",
        "3",
        "--output",
        str(result_path),
    ]
    subprocess.run(cmd, cwd=tmp_path, check=True, timeout=30)
    result = json.loads(result_path.read_text())
    assert result["total_pipeline_runs"] == 4 and not result["cache_enabled"]
    assert result["warmup"] == 1 and result["repeats"] == 3
    assert result["input"]["width"] == 60 and result["reference"]["width"] == 30
    assert result["output"] == dict(width=30, height=40, channels=1)
    assert [s["enabled"] for s in result["steps"]] == [True, False, True, True]
    assert result["steps"][1]["timing_ms"] is None
    assert result["steps"][2]["input"] == dict(w=30, h=40, channels=3)
    expected, details, warning = pipeline(
        a, validate_recipe(dict(version=1, steps=steps)), template_image=ref
    )
    assert (
        warning is None
        and result["output_png_sha256"] == hashlib.sha256(png(expected)).hexdigest()
    )
    reports = {str(i + 1): d["report"] for i, d in enumerate(details) if "report" in d}
    digest = hashlib.sha256(
        json.dumps(
            reports,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    assert result["report_sha256"] == digest
    (tmp_path / "standalone.py").write_text(
        script(validate_recipe(dict(version=1, steps=steps)))
    )
    subprocess.run(
        [
            sys.executable,
            "-I",
            "standalone.py",
            "source.png",
            "standalone.png",
            "--template",
            "ref.png",
            "--report",
            "standalone.json",
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    assert (
        hashlib.sha256((tmp_path / "standalone.png").read_bytes()).hexdigest()
        == result["output_png_sha256"]
    )
    assert json.loads((tmp_path / "standalone.json").read_text()) == reports
    assert (
        result["input"]["source_sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert all(
        len(result[k]["samples_ms"]) == 3
        for k in ("compute_ms", "encode_png_ms", "compute_plus_encode_ms")
    )
    before = result_path.read_bytes()
    assert subprocess.run(cmd, cwd=tmp_path, timeout=30).returncode == 1
    assert result_path.read_bytes() == before


def test_bad_reference_and_bounds(tmp_path, capsys):
    recipe = make_recipe(tmp_path / "recipe.json", [step("invert")])
    source = tmp_path / "source.png"
    source.write_bytes(png(np.zeros((10, 10), np.uint8)))
    for extra in [
        ("--repeats", "0"),
        ("--warmup", "6"),
        ("--repeats", "21"),
        ("--template", str(source)),
    ]:
        assert bench.main([str(recipe), str(source), *extra]) == 1
    assert not capsys.readouterr().out
    recipe = make_recipe(recipe, [step("invert") for _ in range(16)])
    assert bench.main([str(recipe), str(source), "--repeats", "20"]) == 1
    recipe = make_recipe(
        recipe,
        [
            step(
                "mask_logic",
                marks=[],
                threshold=127,
                combine="仅参考",
                edge=0,
                invert="正常",
                output="前景黑底",
            )
        ],
    )
    assert bench.main([str(recipe), str(source)]) == 1
    wrong = tmp_path / "wrong.png"
    wrong.write_bytes(png(np.zeros((8, 9), np.uint8)))
    output = tmp_path / "no.json"
    assert (
        bench.main(
            [
                str(recipe),
                str(source),
                "--template",
                str(wrong),
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert not output.exists()
    recipe.write_text("not json")
    assert (
        bench.main([str(recipe), str(source), "--output", str(output)]) == 1
        and not output.exists()
    )
