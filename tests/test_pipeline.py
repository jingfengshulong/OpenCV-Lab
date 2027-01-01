import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from app import references, sample, samples
from engine import pipeline, script, validate_recipe
from runtime import png

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "recipes").glob("*.json")))
def test_cli(path, tmp_path):
    steps = validate_recipe(json.loads(path.read_text(encoding="utf-8")))
    source = samples.get(
        {
            "parts": "shapes",
            "rings": "shapes",
            "shade": "paper",
            "stripe": "fabrics",
            "chart": "card",
        }.get(path.stem),
        sample,
    )
    source = samples.get(path.stem.split("-")[0], source)
    extra = []
    ref = None
    if path.stem.startswith("atlas-"):
        source = samples["oblique"]
        ref = samples["atlas"]
    elif path.stem == "impulse-median-score":
        source = ref = samples["atlas"]
    elif path.stem == "motion-restore-score":
        source = samples["blurred_chart"]
        ref = references["demo-clean-chart"][1]
    elif path.stem == "flange-mask-score":
        ref = references["demo-flange-truth"][1]
    if ref is not None:
        (tmp_path / "参考.png").write_bytes(png(ref))
        extra = ["--template", "参考.png"]
    out, details, warning = pipeline(source, steps, template_image=ref)
    assert not warning and len(details) == len(steps)
    program = tmp_path / "lab.py"
    program.write_text(script(steps), encoding="utf-8")
    (tmp_path / "原图.png").write_bytes(png(source))
    subprocess.run(
        [sys.executable, program.name, "原图.png", "结果.png", *extra],
        cwd=tmp_path,
        check=True,
    )
    cli = cv2.imdecode(
        np.frombuffer((tmp_path / "结果.png").read_bytes(), np.uint8), -1
    )
    assert np.array_equal(cli, out)


def test_intermediate():
    def item(key, **params):
        return {"op": key, "enabled": True, "params": params}

    steps = [item("invert"), item("grayscale"), item("invert")]
    assert np.array_equal(pipeline(sample, steps, 0)[0], 255 - sample)
    assert np.array_equal(
        pipeline(sample, steps, 1)[0], cv2.cvtColor(255 - sample, cv2.COLOR_BGR2GRAY)
    )
    steps[1]["enabled"] = False
    assert np.array_equal(pipeline(sample, steps)[0], sample)
    ns = {"__name__": "test"}
    exec(script(steps), ns)
    assert np.array_equal(ns["process"](sample), sample)
    steps.append(item("crop", x=90, y=0, width=20, height=80))
    assert "第 4 步" in pipeline(sample, steps, 1)[2]
    with pytest.raises(ValueError, match="第 4 步"):
        pipeline(sample, steps)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        [],
        None,
        {"version": True, "steps": []},
        {"version": 1, "steps": [{}] * 17},
        {"version": 1, "steps": [{"op": "__import__", "enabled": True, "params": {}}]},
        {"version": 1, "steps": [{"op": "invert", "enabled": "false", "params": {}}]},
    ],
)
def test_bad_recipe(bad):
    with pytest.raises(ValueError):
        validate_recipe(bad)
