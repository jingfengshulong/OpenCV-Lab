"""Compare actual validated slider sequences with/without the preview prefix cache."""

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from benchmark_recipe import (
    elapsed,
    image_meta,
    load_image,
    read_bounded,
    stats,
    write_new_json,
)
from engine import pipeline, validate_recipe
from operators import MASK_KEYS, OPS
from preview_cache import PreviewCache
from runtime import png

MAX_VALUES = 12
MAX_TRIALS = 5
MAX_STEP_CALLS = 480


def variants(recipe, step_number, param, values, trials):
    """Validate every requested variant before running any pipeline."""
    steps = validate_recipe(recipe)
    if (
        type(step_number) is not int
        or not 1 <= step_number <= len(steps)
        or not steps[step_number - 1]["enabled"]
    ):
        raise ValueError("步骤号必须指向已启用步骤")
    if type(trials) is not int or not 1 <= trials <= MAX_TRIALS:
        raise ValueError("序列实测次数须为 1–5")
    if not isinstance(values, list) or not 2 <= len(values) <= MAX_VALUES:
        raise ValueError("参数值须为含 2–12 项的 JSON 数组")
    target = steps[step_number - 1]
    spec = next((p for p in OPS[target["op"]]["params"] if p["key"] == param), None)
    if spec is None or spec.get("kind") or not ("options" in spec or "min" in spec):
        raise ValueError("只支持已注册的单一数值或枚举参数（不含结构化参数）")
    if "options" in spec:
        if any(type(v) is not str or v not in spec["options"] for v in values):
            raise ValueError("枚举值不属于该参数选项")
    else:
        try:
            finite = all(type(v) in (int, float) and math.isfinite(v) for v in values)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("滑块值须为有限数值")
    if 2 * len(values) * trials * sum(s["enabled"] for s in steps) > MAX_STEP_CALLS:
        raise ValueError("两种模式合计启用步骤调用上限 480；请缩短序列或减少次数")
    result = []
    for value in values:
        updated = copy.deepcopy(steps)
        updated[step_number - 1]["params"][param] = value
        result.append(validate_recipe({"version": 1, "steps": updated}))
    return result


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compare_sequences(
    source, reference, recipes, step_number, trials, preview, *, clock=perf_counter_ns
):
    index = step_number - 1
    if preview not in ("final", "selected"):
        raise ValueError("预览范围无效")
    if not 1 <= trials <= MAX_TRIALS or not 2 <= len(recipes) <= MAX_VALUES:
        raise ValueError("序列超出限制")
    selected = index if preview == "selected" else -1
    aggregate = {"uncached": [], "reuse": []}
    observed = []
    rows = []
    for trial in range(trials):
        cache = PreviewCache()
        for n, steps in enumerate(recipes):
            outputs = {}
            measurements = {}
            # Alternate mode order for each paired setting. Reuse keeps its
            # own checkpoint between settings, but never between trials.
            order = (
                ("uncached", "reuse") if (trial + n) % 2 == 0 else ("reuse", "uncached")
            )
            for mode in order:
                a = source.copy()
                ref = reference.copy() if reference is not None else None
                capture = {} if steps[index]["op"] in MASK_KEYS else None
                active_cache = cache if mode == "reuse" else None
                start = clock()
                out, details, warning = pipeline(
                    a,
                    steps,
                    preview=selected,
                    focus=index,
                    template_image=ref,
                    capture=capture,
                    preview_cache=active_cache,
                    source_token="slider-benchmark",
                )
                end = clock()
                if warning or len(details) != len(steps):
                    raise ValueError(warning or "配方未完整执行")
                # Everything below is outside the compute wall interval.
                stable = [
                    {k: v for k, v in d.items() if k not in ("ms", "cached")}
                    for d in details
                ]
                main_png = png(out)
                mask_png = (
                    png(capture["mask"]) if capture and "mask" in capture else None
                )
                if capture is not None and mask_png is None:
                    raise ValueError("选中掩码步骤未返回独立掩码")
                signature = dict(
                    output_png_sha256=digest(main_png),
                    mask_png_sha256=digest(mask_png) if mask_png is not None else None,
                    details_sha256=digest(
                        json.dumps(
                            stable,
                            sort_keys=True,
                            ensure_ascii=False,
                            allow_nan=False,
                            separators=(",", ":"),
                        ).encode()
                    ),
                    output=image_meta(out),
                    steps=[
                        dict(
                            input=d["input"],
                            output=dict(w=d["w"], h=d["h"], channels=d["channels"]),
                        )
                        for d in stable
                    ],
                )
                # Also compare actual bytes and structured details within each pair.
                outputs[mode] = (main_png, mask_png, stable, signature)
                hits = [j + 1 for j, d in enumerate(details) if d.get("cached")]
                wall = elapsed(start, end)
                aggregate[mode].append(wall)
                measurements[mode] = dict(
                    wall_ms=wall,
                    cached_step_indices=hits,
                    executed_enabled_steps=sum(s["enabled"] for s in steps) - len(hits),
                    checkpoint_bytes=cache.entry.payload_bytes
                    if active_cache and cache.entry
                    else 0,
                )
            if outputs["uncached"] != outputs["reuse"]:
                raise ValueError(
                    f"第 {trial + 1} 轮第 {n + 1} 个参数值的 PNG、报告、掩码或尺寸不一致"
                )
            signature = outputs["uncached"][-1]
            if trial == 0:
                observed.append(signature)
            elif signature != observed[n]:
                raise ValueError(
                    f"第 {trial + 1} 轮第 {n + 1} 个参数值的重复运行结果不一致"
                )
            rows.append(
                dict(
                    trial=trial + 1,
                    value_index=n + 1,
                    order=list(order),
                    **measurements,
                )
            )
    hit_count = sum(len(row["reuse"]["cached_step_indices"]) for row in rows)
    return dict(
        trials=trials,
        total_pipeline_runs=len(rows) * 2,
        reuse_observed=bool(hit_count),
        cached_steps_total=hit_count,
        reuse_note="观察到前缀复用；实测耗时才是本次性能。"
        if hit_count
        else "未观察到前缀复用（可能是步骤位置、参考图、掩码、禁用步骤、非白名单算子或缓存上限）；不声称存在加速。",
        overall_wall_ms={mode: stats(values) for mode, values in aggregate.items()},
        runs=rows,
        results=observed,
    )


def benchmark(
    recipe_path,
    image_path,
    step_number,
    param,
    values,
    trials=2,
    preview="final",
    reference_path=None,
    *,
    clock=perf_counter_ns,
):
    raw = read_bounded(recipe_path, 65536)
    recipe = json.loads(raw.decode("utf-8-sig"))
    recipes = variants(recipe, step_number, param, values, trials)
    if preview not in ("selected", "final"):
        raise ValueError("预览范围无效")
    needed = any(s["enabled"] and OPS[s["op"]]["external"] for s in recipes[0])
    if needed != (reference_path is not None):
        raise ValueError("有启用的双图步骤时必须提供 --template；否则无需提供")
    source, src_meta = load_image(image_path, clock)
    ref, ref_meta = load_image(reference_path, clock) if needed else (None, None)
    result = compare_sequences(
        source, ref, recipes, step_number, trials, preview, clock=clock
    )
    return dict(
        version=1,
        recipe=recipe,
        recipe_sha256=digest(raw),
        step=step_number,
        parameter=param,
        values=values,
        preview=preview,
        warmup_runs=0,
        timing_unit="ms",
        percentile_method="nearest_rank_ceil_p_times_n",
        environment=dict(
            opencv=cv2.__version__,
            opencv_threads=cv2.getNumThreads(),
            opencv_opencl_enabled=bool(cv2.ocl.useOpenCL()),
            numpy=np.__version__,
            python=sys.version.split()[0],
        ),
        input=src_meta,
        reference=ref_meta,
        **result,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--param", required=True)
    parser.add_argument("--values", required=True, help="JSON 标量数组（2–12 项）")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--preview", choices=("final", "selected"), default="final")
    parser.add_argument("--template", type=Path)
    parser.add_argument("--output", type=Path, help="新 JSON；未指定则输出终端")
    args = parser.parse_args(argv)
    try:
        if args.output is not None and (
            args.output.suffix.lower() != ".json"
            or os.path.lexists(args.output)
            or not args.output.parent.is_dir()
        ):
            raise ValueError("输出须为现有目录下尚不存在的 .json 文件")
        if len(args.values) > 16384:
            raise ValueError("参数值 JSON 超过 16 KiB")
        result = benchmark(
            args.recipe,
            args.image,
            args.step,
            args.param,
            json.loads(args.values),
            args.trials,
            args.preview,
            args.template,
        )
        payload = (
            json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
        )
        if args.output is None:
            print(payload, end="")
        else:
            write_new_json(args.output, payload)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        print(f"序列基准未完成：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
