"""教学配方要证明对齐和清理的效果，而不仅是两端能运行。"""

import json
from pathlib import Path

import numpy as np
import pytest

from app import references, samples
from engine import pipeline, validate_recipe


@pytest.mark.parametrize(
    "recipe,source,reference,intervention,metric,start,end",
    [
        ("impulse-median-score", "atlas", "atlas", 1, "psnr_db", (15, 16), (27, 28)),
        (
            "motion-restore-score",
            "blurred_chart",
            "demo-clean-chart",
            0,
            "psnr_db",
            (30, 31),
            (39, 41),
        ),
        ("atlas-ssim", "oblique", "atlas", 0, "mean_ssim", (0.25, 0.5), (0.85, 1)),
        (
            "flange-mask-score",
            "flange",
            "demo-flange-truth",
            1,
            "iou",
            (0.6, 0.72),
            (0.9, 0.99),
        ),
    ],
)
def test_recipe_ablation(recipe, source, reference, intervention, metric, start, end):
    path = Path(__file__).resolve().parents[1] / "recipes" / (recipe + ".json")
    steps = validate_recipe(json.loads(path.read_text(encoding="utf-8")))
    a, ref = samples[source], references[reference][1]
    clean_reference = ref.copy() if metric == "psnr_db" else None
    for enabled, bounds in [(False, start), (True, end)]:
        steps[intervention]["enabled"] = enabled
        out, details, warning = pipeline(a, steps, template_image=ref)
        assert warning is None and out.shape[:2] == ref.shape[:2]
        report = details[-1]["report"]
        assert bounds[0] < report[metric] < bounds[1]
        if metric == "psnr_db":
            # Measure the image before the amplified residual display.
            candidate = pipeline(a, steps[:-1], template_image=ref)[0]
            mse = np.mean((candidate.astype(np.float64) - ref) ** 2)
            assert report[metric] == pytest.approx(10 * np.log10(255**2 / mse))
            if recipe == "motion-restore-score":
                assert np.array_equal(
                    a,
                    np.rint(
                        np.mean([np.roll(ref, i, axis=1) for i in range(-2, 3)], axis=0)
                    ).astype(np.uint8),
                )
            assert np.array_equal(ref, clean_reference)
        if metric == "iou":
            # Real mounting holes are background, not defects to be filled.
            assert ref[273, 325] == 0 and ref[300, 190] == 255
            assert report["fp"] > 0 and report["fn"] > 0
            assert report["dice"] == pytest.approx(
                2 * report["iou"] / (1 + report["iou"])
            )
