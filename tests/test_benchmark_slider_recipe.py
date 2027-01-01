import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import benchmark_slider_recipe as bench
import engine
from runtime import png

ROOT = Path(__file__).resolve().parents[1]


def step(op, enabled=True, **params):
    return dict(op=op, enabled=enabled, params=params)


def recipe(*steps):
    return dict(version=1, steps=list(steps))


def dct_pipeline():
    return recipe(
        step("dct_restore", keep_x=3, keep_y=3),
        step("resize", percent=75, interp="区域"),
        step("local_normalize", k=3, sigma_floor=5, gain=32),
    )


def source_image():
    y, x = np.indices((40, 60))
    return np.uint8(np.stack((x * 3, y * 4, x + y), axis=-1))


def test_real_recent_cache_trials_counts_and_exact_signatures(monkeypatch):
    a = source_image()
    base = dct_pipeline()
    values = [24, 40, 48]
    original = json.loads(json.dumps(base))
    recipes = bench.variants(base, 3, "gain", values, 2)
    assert base == original
    real = engine.run
    calls = []

    def counted(frame, key, *args, **kw):
        calls.append(key)
        return real(frame, key, *args, **kw)

    monkeypatch.setattr(engine, "run", counted)
    # Pair order alternates, with a new cache at trial boundary. Uncached
    # always executes all three steps; two subsequent reuse hits skip two.
    got = bench.compare_sequences(a, None, recipes, 3, 2, "selected")
    assert got["total_pipeline_runs"] == 12 and got["cached_steps_total"] == 8
    assert got["reuse_observed"] and len(got["results"]) == 3
    assert len(calls) == 28  # 12 calls × 3 − 8 reused steps
    assert [r["reuse"]["cached_step_indices"] for r in got["runs"]] == [
        [],
        [1, 2],
        [1, 2],
        [],
        [1, 2],
        [1, 2],
    ]
    assert all(r["uncached"]["cached_step_indices"] == [] for r in got["runs"])
    assert got["runs"][0]["reuse"]["checkpoint_bytes"] > 0
    assert got["runs"][1]["reuse"]["executed_enabled_steps"] == 1
    assert got["results"][0]["output"] == dict(width=45, height=30, channels=1)
    assert got["results"][0]["steps"][2]["input"] == dict(w=45, h=30, channels=3)
    assert len(got["overall_wall_ms"]["uncached"]["samples_ms"]) == 6
    assert base == original
    # Original raw image remains unchanged by all runs.
    np.testing.assert_array_equal(a, source_image())


def test_real_reference_mask_enum_bypass_and_standalone(tmp_path):
    a = source_image()
    ref = np.zeros((40, 30), np.uint8)
    ref[:, 10:] = 255
    base = recipe(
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
    )
    p = tmp_path / "recipe.json"
    p.write_text(json.dumps(base))
    source = tmp_path / "source.png"
    source.write_bytes(png(a))
    reference = tmp_path / "ref.png"
    reference.write_bytes(png(ref))
    target = tmp_path / "timings.json"
    cmd = [
        sys.executable,
        str(ROOT / "benchmark_slider_recipe.py"),
        str(p),
        str(source),
        "--step",
        "3",
        "--param",
        "invert",
        "--values",
        '["正常","反选"]',
        "--trials",
        "2",
        "--template",
        str(reference),
        "--output",
        str(target),
    ]
    subprocess.run(cmd, cwd=tmp_path, check=True, timeout=30)
    got = json.loads(target.read_text())
    assert got["total_pipeline_runs"] == 8 and not got["reuse_observed"]
    assert "未观察" in got["reuse_note"]
    assert all(
        r["reuse"]["cached_step_indices"] == [] and r["reuse"]["checkpoint_bytes"] == 0
        for r in got["runs"]
    )
    assert all(r["reuse"]["executed_enabled_steps"] == 2 for r in got["runs"])
    assert got["reference"]["width"] == 30
    assert got["results"][0]["mask_png_sha256"] == hashlib.sha256(png(ref)).hexdigest()
    assert (
        got["results"][1]["mask_png_sha256"]
        == hashlib.sha256(png(255 - ref)).hexdigest()
    )
    # Independent full exported code agrees with the measured variant.
    selected = bench.variants(base, 3, "invert", ["正常", "反选"], 2)[1]
    (tmp_path / "lab.py").write_text(engine.script(selected))
    subprocess.run(
        [
            sys.executable,
            "-I",
            "lab.py",
            "source.png",
            "offline.png",
            "--template",
            "ref.png",
            "--mask",
            "offline-mask.png",
            "--report",
            "offline.json",
        ],
        cwd=tmp_path,
        check=True,
        timeout=30,
    )
    assert (
        got["results"][1]["output_png_sha256"]
        == hashlib.sha256((tmp_path / "offline.png").read_bytes()).hexdigest()
    )
    assert (
        got["results"][1]["mask_png_sha256"]
        == hashlib.sha256((tmp_path / "offline-mask.png").read_bytes()).hexdigest()
    )
    before = target.read_bytes()
    assert subprocess.run(cmd, cwd=tmp_path, timeout=30).returncode == 1
    assert target.read_bytes() == before


def test_fake_clock_structure_no_hidden_runs_or_warmups():
    a = np.zeros((12, 12), np.uint8)
    recipes = bench.variants(
        recipe(step("median", k=3), step("binary", level=127, invert="亮")),
        2,
        "level",
        [100, 120],
        1,
    )
    ticks = iter([0, 2, 5, 6, 10, 13, 20, 25])
    got = bench.compare_sequences(
        a, None, recipes, 2, 1, "final", clock=lambda: next(ticks) * 1_000_000
    )
    assert got["total_pipeline_runs"] == 4
    assert got["overall_wall_ms"]["uncached"]["samples_ms"] == [2, 5]
    assert got["overall_wall_ms"]["reuse"]["samples_ms"] == [1, 3]
    assert got["overall_wall_ms"]["reuse"]["median_ms"] == 2
    assert got["runs"][1]["reuse"]["cached_step_indices"] == [1]


@pytest.mark.parametrize(
    "step_number,param,values,trials",
    [
        (0, "gain", [1, 2], 1),
        (4, "gain", [1, 2], 1),
        (3, "not-a-param", [1, 2], 1),
        (3, "gain", [1], 1),
        (3, "gain", [1, 129], 1),
        (3, "gain", [True, 2], 1),
        (3, "gain", [float("nan"), 2], 1),
        (3, "gain", [10**1000, 2], 1),
        (3, "gain", [1.123, 2], 1),
        (3, "gain", [1, 2], 0),
        (3, "gain", [1, 2], 6),
        (3, "gain", list(range(1, 14)), 1),
    ],
)
def test_variants_reject_invalid(step_number, param, values, trials):
    with pytest.raises(ValueError):
        bench.variants(dct_pipeline(), step_number, param, values, trials)


def test_invalid_enum_structured_disabled_and_budget():
    with pytest.raises(ValueError):
        bench.variants(
            recipe(step("binary", level=127, invert="亮")),
            1,
            "invert",
            ["亮", "bad"],
            1,
        )
    disabled = dct_pipeline()
    disabled["steps"][2]["enabled"] = False
    with pytest.raises(ValueError):
        bench.variants(disabled, 3, "gain", [1, 2], 1)
    with pytest.raises(ValueError):
        bench.variants(
            recipe(*[step("binary", level=127, invert="亮") for _ in range(16)]),
            1,
            "level",
            list(range(1, 13)),
            5,
        )


def test_mismatch_or_runtime_failure_does_not_emit_result(tmp_path, monkeypatch):
    a = source_image()
    recipes = bench.variants(dct_pipeline(), 3, "gain", [24, 48], 1)
    real = bench.pipeline

    def drift(*args, **kwargs):
        out, details, warning = real(*args, **kwargs)
        if kwargs["preview_cache"] is not None:
            out = out.copy()
            out[0, 0] ^= 255
        return out, details, warning

    monkeypatch.setattr(bench, "pipeline", drift)
    with pytest.raises(ValueError, match="不一致"):
        bench.compare_sequences(a, None, recipes, 3, 1, "final")
    p = tmp_path / "recipe.json"
    p.write_text(json.dumps(dct_pipeline()))
    source = tmp_path / "source.png"
    source.write_bytes(png(a))
    output = tmp_path / "no.json"
    assert (
        bench.main(
            [
                str(p),
                str(source),
                "--step",
                "3",
                "--param",
                "gain",
                "--values",
                "[24,48]",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert not output.exists()


def test_cli_pure_selected_and_bad_template(tmp_path):
    p = tmp_path / "recipe.json"
    p.write_text(json.dumps(dct_pipeline()))
    src = tmp_path / "input.png"
    src.write_bytes(png(source_image()))
    command = [
        sys.executable,
        str(ROOT / "benchmark_slider_recipe.py"),
        str(p),
        str(src),
        "--step",
        "3",
        "--param",
        "gain",
        "--values",
        "[24,48]",
        "--trials",
        "2",
        "--preview",
        "selected",
    ]
    completed = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30
    )
    result = json.loads(completed.stdout)
    assert result["reuse_observed"] and result["cached_steps_total"] == 4
    assert result["preview"] == "selected" and result["warmup_runs"] == 0
    assert result["input"]["width"] == 60 and result["reference"] is None
    assert result["results"][0]["output"]["width"] == 45
    assert (
        subprocess.run(
            command + ["--template", str(src)], cwd=tmp_path, timeout=30
        ).returncode
        == 1
    )
    missing = tmp_path / "missing" / "new.json"
    assert (
        subprocess.run(
            command + ["--output", str(missing)], cwd=tmp_path, timeout=30
        ).returncode
        == 1
    )


def test_selected_intermediate_size_and_downstream_report():
    a = source_image()
    recipes = bench.variants(dct_pipeline(), 2, "percent", [50, 75], 1)
    result = bench.compare_sequences(a, None, recipes, 2, 1, "selected")
    assert [r["reuse"]["cached_step_indices"] for r in result["runs"]] == [[], [1]]
    for steps, sig, wh in zip(
        recipes, result["results"], [(30, 20), (45, 30)], strict=True
    ):
        assert sig["output"] == dict(width=wh[0], height=wh[1], channels=3)
        assert sig["steps"][2]["output"] == dict(w=wh[0], h=wh[1], channels=1)
        out, _, warning = engine.pipeline(a, steps, preview=1, focus=1)
        assert warning is None
        assert sig["output_png_sha256"] == hashlib.sha256(png(out)).hexdigest()
