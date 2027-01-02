"""将实验台 JSON 配方递归应用到图片目录。直接调用与页面相同的处理引擎。"""

import argparse
import json
import os
import stat
from pathlib import Path

import cv2

from engine import pipeline, validate_recipe
from operators import MASK_KEYS, OPS
from runtime import MAX_BYTES, decode, png

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def read_image(path):
    with path.open("rb") as stream:
        return decode(stream.read(MAX_BYTES + 1))


def manifest_file(root):
    index = 1
    while True:
        name = "manifest.jsonl" if index == 1 else f"manifest-{index}.jsonl"
        try:
            # Escape POSIX surrogateescape filenames as JSON \uXXXX while retaining readable Unicode.
            return (root / name).open("x", encoding="utf-8", errors="backslashreplace")
        except FileExistsError:
            index += 1


def linked(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def paired_root(path):
    """Reject redirections before resolving, including existing parent components."""
    absolute = path.absolute()
    if any(linked(part) for part in (absolute, *absolute.parents)):
        raise ValueError("配对模式的源、参考和输出目录不能经过链接或重定向目录")
    resolved = absolute.resolve()
    if resolved != Path(os.path.normpath(absolute)):
        raise ValueError("配对模式的目录不能经过重定向")
    return resolved


def paired_image(root, relative):
    image, identity, _ = paired_image_with_bytes(root, relative)
    return image, identity


def paired_image_with_bytes(root, relative):
    """Decode once; return the stat and bounded encoded bytes from that same open."""
    if relative.anchor or ".." in relative.parts or not relative.name:
        raise ValueError("参考图名称必须是图库内的相对路径")
    try:
        path = root
        for part in relative.parts:
            path = path / part
            if linked(path) or path.resolve() != path:
                raise ValueError("配对参考图路径不能经过链接或重定向目录")
        if not path.exists():
            raise ValueError("缺少同路径的配对参考图")
        if not path.is_file():
            raise ValueError("配对参考图不是普通文件")
        # O_NONBLOCK also avoids hanging on a FIFO substituted before open on POSIX.
        flags = (
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        with os.fdopen(
            os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb"
        ) as stream:
            identity = os.fstat(stream.fileno())
            if not stat.S_ISREG(identity.st_mode):
                raise ValueError("配对参考图不是普通文件")
            data = stream.read(MAX_BYTES + 1)
    except (OSError, RuntimeError) as exc:
        # OS errors often contain absolute paths; the manifest already names the pair.
        raise ValueError("无法读取配对参考图，请检查路径和权限") from exc
    try:
        return decode(data)[0], identity, data
    except ValueError as exc:
        raise ValueError(f"配对参考图解码失败：{exc}") from exc


def write_new_group(target, paths, data):
    """Never replace an existing artifact; clean up our own files on ordinary write errors."""
    created = {}
    try:
        for kind, relative in paths.items():
            path = target / relative
            with path.open("xb") as stream:
                created[path] = os.fstat(stream.fileno())
                stream.write(data[kind])
    except OSError:
        for path, identity in created.items():
            try:
                if os.path.samestat(identity, path.lstat()):
                    path.unlink()
            except FileNotFoundError:
                pass
        raise


def process_one(
    source,
    target,
    relative,
    steps,
    patch,
    mask_step=-1,
    reports=False,
    template_dir=None,
):
    suffixes = {"output": ".png"}
    if mask_step >= 0:
        suffixes["mask"] = ".mask.png"
    if reports:
        suffixes["report"] = ".report.json"
    paths = {k: relative.with_name(relative.name + v) for k, v in suffixes.items()}
    row = {"input": relative.as_posix(), **{k: p.as_posix() for k, p in paths.items()}}
    if template_dir is not None:
        row["reference"] = relative.as_posix()
    try:
        reference_stat = None
        if template_dir is not None:
            patch, reference_stat = paired_image(template_dir, relative)
        parent = target
        for part in relative.parent.parts:
            parent = parent / part
            if linked(parent) or parent.resolve() != parent:
                raise ValueError("输出子目录不能是链接或重定向目录")
            parent.mkdir(exist_ok=True)
        existing = []
        for relative_dest in paths.values():
            dest = target / relative_dest
            if os.path.lexists(dest):
                if linked(dest) or not dest.is_file():
                    raise ValueError(
                        f"输出路径被链接、目录或特殊文件占用：{relative_dest}"
                    )
                if dest.samefile(source / relative):
                    raise ValueError(f"输出文件与原图指向同一文件：{relative_dest}")
                if reference_stat is not None and os.path.samestat(
                    dest.stat(), reference_stat
                ):
                    raise ValueError(
                        f"输出文件与配对参考图指向同一文件：{relative_dest}"
                    )
                existing.append(relative_dest.as_posix())
        if len(existing) == len(paths):
            return {**row, "status": "skipped", "reason": "目标已存在"}
        if existing:
            raise ValueError(
                "部分目标已存在，未补写或覆盖；请使用新输出目录：" + "、".join(existing)
            )
        original, note = read_image(source / relative)
        row["input_note"] = note
        capture = {} if mask_step >= 0 else None
        result, details, _ = pipeline(
            original, steps, template_image=patch, focus=mask_step, capture=capture
        )
        data = {"output": png(result)}
        if mask_step >= 0:
            data["mask"] = png(capture["mask"])
            row["mask_step"] = mask_step + 1
        if reports:
            measurements = {
                str(i): detail["report"]
                for i, detail in enumerate(details, 1)
                if "report" in detail
            }
            data["report"] = json.dumps(
                measurements, ensure_ascii=False, allow_nan=False
            ).encode("utf-8")
        write_new_group(target, paths, data)
        return {**row, "status": "ok", "shape": list(result.shape)}
    except Exception as exc:
        reason = (
            exc.strerror
            if template_dir is not None and isinstance(exc, OSError)
            else str(exc)
        )
        return {**row, "status": "error", "reason": reason or type(exc).__name__}


def batch(
    recipe,
    source,
    target,
    template=None,
    *,
    masks=False,
    reports=False,
    template_dir=None,
):
    if template_dir is not None:
        if template is not None:
            raise ValueError("--template-dir 和 --template 不能同时使用")
        source, target, template_dir = map(paired_root, (source, target, template_dir))
        if not template_dir.is_dir():
            raise ValueError("--template-dir 必须是存在的参考图目录")
        if any(
            template_dir.is_relative_to(p) or p.is_relative_to(template_dir)
            for p in (source, target)
        ):
            raise ValueError("参考图目录与输入、输出目录不能相同或互相嵌套")
    else:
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
    mask_step = -1
    if masks:
        mask_step = max(
            (i for i, s in enumerate(steps) if s["enabled"] and s["op"] in MASK_KEYS),
            default=-1,
        )
        if mask_step < 0:
            raise ValueError("--masks 需要至少一个支持独立掩码的已启用步骤")
    needs_template = any(s["enabled"] and OPS[s["op"]]["external"] for s in steps)
    if template_dir is not None and not needs_template:
        raise ValueError("--template-dir 仅用于含有已启用双图步骤的配方")
    if needs_template and template is None and template_dir is None:
        raise ValueError(
            "启用双图步骤的配方需要 --template 参考图或 --template-dir 参考图目录"
        )
    patch = read_image(template)[0] if needs_template and template is not None else None
    target.mkdir(parents=True, exist_ok=True)
    counts = {"ok": 0, "skipped": 0, "error": 0}
    with manifest_file(target) as report:

        def log(row):
            counts[row["status"]] += 1
            report.write(json.dumps(row, ensure_ascii=False) + "\n")
            report.flush()

        def walk_error(exc):
            if template_dir is not None:
                log(
                    {
                        "input": Path(exc.filename).relative_to(source).as_posix(),
                        "status": "error",
                        "reason": exc.strerror or "无法读取输入目录",
                    }
                )
            else:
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
                log(
                    process_one(
                        source,
                        target,
                        path.relative_to(source),
                        steps,
                        patch,
                        mask_step,
                        reports,
                        template_dir,
                    )
                )
    print(
        f"成功 {counts['ok']}，跳过 {counts['skipped']}，失败 {counts['error']}。清单 {report.name}"
    )
    return 1 if counts["error"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="保存的 JSON 配方")
    parser.add_argument("source", type=Path, help="递归读取的图片目录")
    parser.add_argument("target", type=Path, help="独立目标目录，已有结果跳过")
    refs = parser.add_mutually_exclusive_group()
    refs.add_argument(
        "--template", type=Path, help="所有双图步骤共用的模板或参考图路径"
    )
    refs.add_argument(
        "--template-dir",
        type=Path,
        help="按原图相对路径（含扩展名）逐张配对的参考图目录",
    )
    parser.add_argument(
        "--masks",
        action="store_true",
        help="逐图另存最后一个已启用标注步骤的独立二值 PNG",
    )
    parser.add_argument(
        "--reports", action="store_true", help="逐图另存按步骤编号组织的测量 JSON"
    )
    args = parser.parse_args()
    try:
        return batch(
            args.recipe,
            args.source,
            args.target,
            args.template,
            masks=args.masks,
            reports=args.reports,
            template_dir=args.template_dir,
        )
    except (ValueError, OSError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
