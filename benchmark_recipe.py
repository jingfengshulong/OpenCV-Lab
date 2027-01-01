"""Benchmark an actual saved OpenCV Lab recipe, without a server or preview cache."""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from engine import pipeline, validate_recipe
from operators import OPS
from runtime import MAX_BYTES, decode, png

MAX_WARMUP = 5
MAX_REPEATS = 20
MAX_STEP_CALLS = 240


def elapsed(before, after):
    return (after - before) / 1_000_000


def stats(samples):
    """Milliseconds; P95 is nearest-rank percentile of measured trials."""
    if not samples or not all(math.isfinite(v) and v >= 0 for v in samples):
        raise ValueError("计时样本须为非空有限非负数")
    ordered = sorted(samples)
    return dict(
        samples_ms=samples,
        median_ms=statistics.median(samples),
        p95_ms=ordered[math.ceil(0.95 * len(ordered)) - 1],
        min_ms=ordered[0],
        max_ms=ordered[-1],
    )


def image_meta(a):
    return dict(
        width=a.shape[1], height=a.shape[0], channels=1 if a.ndim == 2 else a.shape[2]
    )


def read_bounded(path, limit):
    if not path.is_file():
        raise ValueError("输入须为普通文件")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("输入文件为空或超出大小限制")
    return data


def load_image(path, clock):
    start = clock()
    raw = read_bounded(path, MAX_BYTES)
    a, note = decode(raw)
    end = clock()
    return a, dict(
        **image_meta(a),
        read_decode_ms=elapsed(start, end),
        decode_note=note,
        source_sha256=hashlib.sha256(raw).hexdigest(),
    )


def check_counts(steps, warmup, repeats):
    if (
        type(warmup) is not int
        or not 0 <= warmup <= MAX_WARMUP
        or type(repeats) is not int
        or not 1 <= repeats <= MAX_REPEATS
    ):
        raise ValueError("预热次数须为 0–5，实测次数须为 1–20")
    enabled = sum(s["enabled"] for s in steps)
    if not enabled:
        raise ValueError("配方至少需要一个启用步骤")
    if enabled * (warmup + repeats) > MAX_STEP_CALLS:
        raise ValueError("启用步骤数 × 总运行次数最多 240，请减少实测或预热次数")


def measure_runs(source, steps, ref, warmup, repeats, *, clock=perf_counter_ns):
    check_counts(steps, warmup, repeats)
    compute, encoding, total = [], [], []
    step_samples = [[] for _ in steps]
    identity = None
    for i in range(warmup + repeats):
        # Independent input arrays outside the measured intervals.
        a = source.copy()
        template = ref.copy() if ref is not None else None
        start = clock()
        out, details, warning = pipeline(
            a, steps, template_image=template, preview_cache=None
        )
        middle = clock()
        encoded = png(out)
        end = clock()
        if warning or len(details) != len(steps):
            raise ValueError(warning or "配方没有完整执行")
        reports = {
            str(j + 1): item["report"]
            for j, item in enumerate(details)
            if "report" in item
        }
        report_sha = hashlib.sha256(
            json.dumps(
                reports,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        shapes = [
            dict(
                input=item["input"],
                output=dict(w=item["w"], h=item["h"], channels=item["channels"]),
            )
            for item in details
        ]
        signature = dict(
            png_sha256=hashlib.sha256(encoded).hexdigest(),
            report_sha256=report_sha,
            output=image_meta(out),
            steps=shapes,
        )
        if identity is None:
            identity = signature
        elif signature != identity:
            raise ValueError(
                "重复运行的 PNG、结构化报告或步骤尺寸不一致；不能将不同结果当成同一基准"
            )
        if i >= warmup:
            compute.append(elapsed(start, middle))
            encoding.append(elapsed(middle, end))
            total.append(elapsed(start, end))
            for s, detail, samples in zip(steps, details, step_samples, strict=True):
                if s["enabled"]:
                    samples.append(detail["ms"])
    return dict(
        compute_ms=stats(compute),
        encode_png_ms=stats(encoding),
        compute_plus_encode_ms=stats(total),
        output=identity["output"],
        output_png_sha256=identity["png_sha256"],
        report_sha256=identity["report_sha256"],
        steps=[
            dict(
                step=i + 1,
                op=s["op"],
                enabled=s["enabled"],
                **shape,
                timing_ms=stats(step_samples[i]) if s["enabled"] else None,
            )
            for i, (s, shape) in enumerate(zip(steps, identity["steps"], strict=True))
        ],
    )


def benchmark(
    recipe_path,
    image_path,
    reference_path=None,
    warmup=2,
    repeats=5,
    *,
    clock=perf_counter_ns,
):
    raw = read_bounded(recipe_path, 65536)
    steps = validate_recipe(json.loads(raw.decode("utf-8-sig")))
    check_counts(steps, warmup, repeats)
    needs_ref = any(s["enabled"] and OPS[s["op"]]["external"] for s in steps)
    if needs_ref and reference_path is None:
        raise ValueError("配方含启用的双图步骤，请提供 --template")
    if not needs_ref and reference_path is not None:
        raise ValueError("没有启用的双图步骤，不需要 --template")
    source, meta = load_image(image_path, clock)
    ref, ref_meta = load_image(reference_path, clock) if needs_ref else (None, None)
    measurements = measure_runs(source, steps, ref, warmup, repeats, clock=clock)
    return dict(
        version=1,
        recipe={"version": 1, "steps": steps},
        recipe_sha256=hashlib.sha256(raw).hexdigest(),
        warmup=warmup,
        repeats=repeats,
        total_pipeline_runs=warmup + repeats,
        cache_enabled=False,
        percentile_method="nearest_rank_ceil_p_times_n",
        timing_unit="ms",
        step_timing_precision_ms=0.01,
        environment=dict(
            opencv=cv2.__version__,
            opencv_threads=cv2.getNumThreads(),
            opencv_opencl_enabled=bool(cv2.ocl.useOpenCL()),
            numpy=np.__version__,
            python=sys.version.split()[0],
        ),
        input=meta,
        reference=ref_meta,
        **measurements,
    )


def write_new_json(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        identity = os.fstat(stream.fileno())
        try:
            stream.write(payload)
            stream.flush()
        except BaseException:
            stream.close()
            if path.exists() and os.path.samestat(identity, path.lstat()):
                path.unlink()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--template", type=Path, help="仅在有启用的双图步骤时提供")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--output", type=Path, help="可选新 JSON 文件，不覆盖；默认输出到终端"
    )
    args = parser.parse_args(argv)
    try:
        if args.output is not None and (
            args.output.suffix.lower() != ".json" or os.path.lexists(args.output)
        ):
            raise ValueError("输出须为尚不存在的新 .json 文件")
        if args.output is not None and not args.output.parent.is_dir():
            raise ValueError("输出目录须已存在")
        result = benchmark(
            args.recipe, args.image, args.template, args.warmup, args.repeats
        )
        payload = (
            json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
        )
        if args.output is not None:
            write_new_json(args.output, payload)
        else:
            print(payload, end="")
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        print(f"基准未完成：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
