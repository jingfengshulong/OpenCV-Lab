"""将实验台 JSON 配方递归应用到图片目录。直接调用与页面相同的处理引擎。"""

import argparse
import json
import os
from pathlib import Path

import cv2

from engine import pipeline, validate_recipe
from operators import OPS
from runtime import MAX_BYTES, decode, png

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def read_image(path):
    with path.open("rb") as stream:
        return decode(stream.read(MAX_BYTES + 1))


def manifest_file(root):
    index = 1
    while True:
        name = "manifest.jsonl" if index == 1 else f"manifest-{index}.jsonl"
        try:
            return (root / name).open("x", encoding="utf-8")
        except FileExistsError:
            index += 1


def linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def process_one(source, target, relative, steps, patch):
    output = relative.with_name(relative.name + ".png")
    dest = target / output
    row = {"input": relative.as_posix(), "output": output.as_posix()}
    try:
        parent = target
        for part in relative.parent.parts:
            parent = parent / part
            if linked(parent) or parent.resolve() != parent:
                raise ValueError("输出子目录不能是链接或重定向目录")
            parent.mkdir(exist_ok=True)
        if os.path.lexists(dest):
            if linked(dest) or not dest.is_file():
                raise ValueError("输出路径被链接、目录或特殊文件占用")
            if dest.samefile(source / relative):
                raise ValueError("输出文件与原图指向同一文件")
            return {**row, "status": "skipped", "reason": "目标已存在"}
        original, note = read_image(source / relative)
        row["input_note"] = note
        result, _, _ = pipeline(original, steps, template_image=patch)
        data = png(result)
        # 排他创建，即使在计算期间有同名文件写入也不会覆盖。
        with dest.open("xb") as stream:
            stream.write(data)
        return {**row, "status": "ok", "shape": list(result.shape)}
    except Exception as exc:
        return {**row, "status": "error", "reason": str(exc) or type(exc).__name__}


def batch(recipe, source, target, template=None):
    source, target = source.resolve(), target.resolve()
    if not source.is_dir():
        raise ValueError("输入必须是存在的目录")
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("输入和输出目录不能相同或互相嵌套")
    with recipe.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("配方超过 64 KiB")
    steps = validate_recipe(json.loads(raw.decode("utf-8-sig")))
    needs_template = any(s["enabled"] and OPS[s["op"]]["external"] for s in steps)
    if needs_template and template is None:
        raise ValueError("启用双图步骤的配方需要 --template 参考图路径")
    patch = read_image(template)[0] if needs_template else None
    target.mkdir(parents=True, exist_ok=True)
    counts = {"ok": 0, "skipped": 0, "error": 0}
    with manifest_file(target) as report:

        def log(row):
            counts[row["status"]] += 1
            report.write(json.dumps(row, ensure_ascii=False) + "\n")
            report.flush()

        def walk_error(exc):
            log({"input": str(exc.filename), "status": "error", "reason": str(exc)})

        for root, dirs, files in os.walk(source, onerror=walk_error, followlinks=False):
            base = Path(root)
            dirs[:] = sorted(
                d
                for d in dirs
                if not linked(base / d) and (base / d).resolve() == base / d
            )
            for name in sorted(files):
                path = base / name
                if (
                    path.suffix.lower() not in EXTENSIONS
                    or linked(path)
                    or not path.is_file()
                ):
                    continue
                log(process_one(source, target, path.relative_to(source), steps, patch))
    print(
        f"成功 {counts['ok']}，跳过 {counts['skipped']}，失败 {counts['error']}。清单 {report.name}"
    )
    return 1 if counts["error"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="保存的 JSON 配方")
    parser.add_argument("source", type=Path, help="递归读取的图片目录")
    parser.add_argument("target", type=Path, help="独立目标目录，已有结果跳过")
    parser.add_argument(
        "--template", type=Path, help="所有双图步骤共用的模板或参考图路径"
    )
    args = parser.parse_args()
    try:
        return batch(args.recipe, args.source, args.target, args.template)
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
