"""From the checkout: python -m tools.benchmark_slider. No files or services needed."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient

import app as server
from operators import OPS
from runtime import png


def step(key, **updates):
    defaults = {p["key"]: p["default"] for p in OPS[key]["params"]}
    return {"op": key, "enabled": True, "params": {**defaults, **updates}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=("threshold", "clahe", "guided", "scan", "intermediate"),
        default="threshold",
    )
    args = parser.parse_args()
    client = TestClient(server.app, base_url="http://127.0.0.1", headers={"x-lab": "1"})
    y, x = np.indices((768, 1024))
    ramp = np.clip(25 + (x // 100 % 2) * 65 + (y // 100 % 2) * 90, 0, 255)
    pixels = np.clip(
        ramp[..., None] + np.random.default_rng(54).integers(-25, 26, (768, 1024, 3)),
        0,
        255,
    ).astype(np.uint8)
    token = client.post("/api/upload", content=png(pixels)).json()["token"]
    scan = args.scenario == "scan"
    middle = args.scenario == "intermediate"
    if scan or middle:
        steps = [
            step("guided_smooth"),
            step("tone_curve", y64=32),
            step("gaussian"),
            step("otsu"),
        ]
        slider = "k × sigma"
    elif args.scenario == "guided":
        steps = [step("guided_smooth"), step("tone_curve", y64=32), step("binary")]
        slider = "level"
    elif args.scenario == "clahe":
        steps = [step("clahe"), step("median", k=7), step("canny", high=200)]
        slider = "low"
    else:
        steps = [step("median", k=11), step("gaussian"), step("binary")]
        slider = "level"
    print(f"{args.scenario}: {pixels.shape[1]}x{pixels.shape[0]}, changing {slider}")
    data = {"token": token, "recipe": {"version": 1, "steps": steps}, "focus": 2}
    if scan:
        del data["focus"]
        data.update(thumbnail=True, scanFocus=2, preview=-1)
    elif middle:
        data["preview"] = data["focus"]
    store = server.preview_cache
    times = {"full": [], "reuse": []}

    def sample(mode):
        server.preview_cache = store if mode == "reuse" else None
        try:
            start = perf_counter()
            result = client.post("/api/render", json=data)
            wall = (perf_counter() - start) * 1000
            result.raise_for_status()
            result = result.json()
            return wall, result
        finally:
            server.preview_cache = store

    sample("full")
    if scan or middle:
        # Same six settings for a thumbnail sweep and a full-size middle preview.
        # Include the cost of populating the checkpoint in the first request.
        trials = [{"k": k, "sigma": s} for k in (3, 9) for s in (0.5, 1.5, 3.5)]
    else:
        sample("reuse")
        trials = [{slider: value} for value in range(95, 155, 5)]
    for i, params in enumerate(trials):
        steps[2]["params"].update(params)
        outputs = []
        for mode in ("full", "reuse") if i % 2 == 0 else ("reuse", "full"):
            wall, result = sample(mode)
            if scan:
                assert (
                    result["frame"]["width"] == 1024 and result["image"]["width"] == 640
                )
                assert result["details"][-1]["report"]["op"] == "otsu"
            if middle:
                assert (
                    result["image"]["width"] == 1024
                    and result["frame"]["channels"] == 3
                )
                assert result["details"][-1]["report"]["op"] == "otsu"
                assert result["previewCode"] and result["stepCode"] and result["code"]
            outputs.append(
                {
                    **result,
                    "ms": None,
                    "details": [
                        {k: v for k, v in d.items() if k not in {"ms", "cached"}}
                        for d in result["details"]
                    ],
                }
            )
            assert sum(bool(d.get("cached")) for d in result["details"]) == (
                2 if mode == "reuse" and (not (scan or middle) or i > 0) else 0
            )
            times[mode].append((wall, result["ms"]))
        assert outputs[0] == outputs[1]
    entry = store.entry
    print(
        f"verified identical PNG + non-timing response fields for all {len(trials)} pairs; checkpoint payload {entry.payload_bytes:,} bytes (pixels {entry.frame.nbytes:,}, serialized metadata {entry.payload_bytes - entry.frame.nbytes:,})"
    )
    for mode, pairs in times.items():
        print(
            f"{mode}: median TestClient POST {median(p[0] for p in pairs):.2f} ms; pipeline {median(p[1] for p in pairs):.2f} ms ({len(pairs)} requests)"
        )


if __name__ == "__main__":
    main()
