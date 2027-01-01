import ast
import inspect
import math
from functools import lru_cache
from time import perf_counter

import cv2

import runtime
from mask_ops import valid_strokes
from operators import FUNCS, HELPERS, MASK_KEYS, MEASURED, OPS, TERMINAL


def validate(key, params):
    if type(key) is not str or key not in OPS or type(params) is not dict:
        raise ValueError("未知算子或参数格式错误")
    spec = OPS[key]["params"]
    if set(params) != {p["key"] for p in spec}:
        raise ValueError("参数缺失或包含未知字段")
    for p in spec:
        v = params[p["key"]]
        if p.get("kind") == "strokes":
            valid = valid_strokes(v)
        elif "options" in p:
            valid = v in p["options"]
        else:
            valid = (
                type(v) in (int, float)
                and p["min"] <= v <= p["max"]
                and (type(p["step"]) is not int or type(v) is int)
                and math.isclose(
                    (v - p["min"]) / p["step"],
                    round((v - p["min"]) / p["step"]),
                    abs_tol=1e-7,
                )
            )
        if not valid:
            raise ValueError(p["label"] + " 取值或步长不合法")
    return {p["key"]: params[p["key"]] for p in spec}


def run(a, key, params, template_image=None, *, report=None, masks=None):
    kwargs = validate(key, params)
    if OPS[key]["external"]:
        kwargs["template_image"] = template_image
    result = FUNCS[key](a, **kwargs)
    if key in MEASURED:
        if key in MASK_KEYS:
            result, data, mask = result
            if masks is not None:
                masks["mask"] = mask
        else:
            result, data = result
        if report is not None:
            report.update(data, op=key, params=params)
    return result


MAIN = """
if __name__ == "__main__":
    import argparse
    import json
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(description="用 OpenCV Lab 配方处理单张图像")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report",type=Path,help="可选，按步骤序号另存特征 JSON（不覆盖）")
    if HAS_MASK:
        parser.add_argument("--mask", type=Path, help="最后一个标注步骤的独立全尺寸二值 PNG，不覆盖")
    if NEED_TEMPLATE:
        parser.add_argument("--template", required=True, type=Path, help="额外的模板图像路径")
    args = parser.parse_args()
    if cv2.__version__ != CV_VERSION:
        print(f"注意：预览使用 OpenCV {CV_VERSION}，当前为 {cv2.__version__}", file=sys.stderr)
    try:
        if args.output.suffix.lower() != ".png" or args.output.resolve() == args.input.resolve():
            raise ValueError("请另存为 PNG")
        with args.input.open("rb") as f:
            original, note = decode(f.read(MAX_BYTES + 1))
        template_image = None
        if NEED_TEMPLATE:
            if args.output.resolve() == args.template.resolve():
                raise ValueError("输出文件不能覆盖模板")
            with args.template.open("rb") as f:
                template_image, _ = decode(f.read(MAX_BYTES + 1))
        if args.output.exists() and (args.output.samefile(args.input) or (NEED_TEMPLATE and args.output.samefile(args.template))):
            raise ValueError("输出文件不能覆盖输入或参考图")
        if HAS_MASK and args.mask and (args.mask.suffix.lower() != ".png" or args.mask.resolve() == args.output.resolve() or args.mask.exists()):
            raise ValueError("请为掩码指定独立且尚不存在的 PNG 路径")
        result, reports, last_mask = process_outputs(original, template_image)
        if args.report:
            if args.report.suffix.lower() != ".json":
                raise ValueError("特征报告请使用 .json 后缀")
            with args.report.open("x", encoding="utf-8") as stream:
                json.dump(reports, stream, ensure_ascii=False, allow_nan=False)
        if HAS_MASK and args.mask:
            with args.mask.open("xb") as stream:
                stream.write(png(last_mask))
        args.output.write_bytes(png(result))
        print(note, result.shape, args.output)
    except (OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))
"""


MAX_STEPS = 16


def validate_recipe(recipe):
    if (
        type(recipe) is not dict
        or set(recipe) != {"version", "steps"}
        or type(recipe["version"]) is not int
        or recipe["version"] != 1
        or type(recipe["steps"]) is not list
        or len(recipe["steps"]) > MAX_STEPS
    ):
        raise ValueError("配方须为版本 1 且最多 16 步")
    steps = []
    for i, step in enumerate(recipe["steps"], 1):
        try:
            if (
                type(step) is not dict
                or set(step) != {"op", "params", "enabled"}
                or type(step["enabled"]) is not bool
            ):
                raise ValueError("步骤格式无效")
            steps.append({**step, "params": validate(step["op"], step["params"])})
        except ValueError as exc:
            raise ValueError(f"第 {i} 步 · {exc}") from exc
    return steps


def advance_annotation(annotation, key, params):
    # 旧配方仍可对标注像素做普通图像处理，但避免把标注当成原始对应点。
    if annotation in MASK_KEYS:
        raise ValueError("透明或叠加图只能用于末步，请改为二值掩码或前景黑底再追加")
    if annotation in TERMINAL or (
        annotation and key in ("register_pair", "match_lines", "phase_shift")
    ):
        raise ValueError(
            f"{OPS[annotation]['title']} 是标记图，请将它置于末步或禁用后再处理"
        )
    if key in MASK_KEYS and params.get("output") in (
        "叠加检查",
        "透明抠图",
        "紧裁透明",
    ):
        return key
    if key in TERMINAL or key in {
        "orb",
        "ellipse_fit",
        "defects",
        "voronoi",
        "corners",
        "contours",
        "polygons",
        "lines",
        "lsd",
        "circles",
        "measure",
        "components",
        "external_match",
        "template",
    }:
        return key
    return annotation


def pipeline(a, steps, preview=-1, template_image=None, *, capture=None, focus=-1):
    """执行已校验配方，仅保留请求查看的中间图。"""
    if type(preview) is not int or not -1 <= preview < len(steps):
        raise ValueError("预览步骤无效")
    selected = None
    annotation = None
    details = []
    for i, step in enumerate(steps):
        start = perf_counter()
        key = step["op"]
        try:
            before = {
                "w": a.shape[1],
                "h": a.shape[0],
                "channels": 1 if a.ndim == 2 else a.shape[2],
            }
            report = {}
            if step["enabled"]:
                annotation = advance_annotation(annotation, key, step["params"])
                a = run(
                    a,
                    key,
                    step["params"],
                    template_image,
                    report=report,
                    masks=capture if i == focus else None,
                )
            if i == preview:
                selected = a
            details.append(
                {
                    "input": before,
                    **({"report": report} if report else {}),
                    "conversion": conversion(step, before["channels"]),
                    "w": a.shape[1],
                    "h": a.shape[0],
                    "channels": 1 if a.ndim == 2 else a.shape[2],
                    "ms": round((perf_counter() - start) * 1000, 2),
                }
            )
        except (ValueError, cv2.error) as exc:
            reason = (
                str(exc)
                if isinstance(exc, ValueError)
                else "OpenCV 无法处理此尺寸或参数"
            )
            message = f"第 {i + 1} 步 · {OPS[key]['title']} · {reason}"
            if selected is not None:
                return selected, details, message
            raise ValueError(message) from exc
    return selected if selected is not None else a, details, None


def conversion(step, channels):
    if not step["enabled"]:
        return "已禁用，输入原样传递"
    key = step["op"]
    if key in MASK_KEYS:
        return step["params"].get("output", "修补图") + " · 独立掩码为输入尺寸 0/255"
    if key in TERMINAL:
        return "按灰度提取 · 仅输出末步 BGR 标记图"
    if key == "phase_shift":
        return "灰度浮点去均值并补零到偶数最优尺寸 · 输入向参考平移，保留输入通道"
    if key in ("coherence", "phase_only", "dct_map"):
        return "灰度计算 · 浮点响应映射到 8 位显示"
    if key == "register_pair":
        return "两图按灰度匹配 · 输入映射到参考图坐标"
    if key == "pair_diff":
        return "两图转为相同通道 · " + step["params"]["space"]
    if key == "pair_hist":
        params = step["params"]
        return f"两图分别统计 {params['space']} · 按各自像素数归一化 · {params['view']}"
    if key == "pair_mask":
        return "参考转灰度遮罩 · 输入保留通道"
    code = implementation(key)
    notes = []
    if channels == 3 and "gray(a)" in code:
        notes.append("BGR → 灰度计算")
    if channels == 1 and "bgr(a)" in code:
        notes.append("灰度扩展为 BGR")
    if key == "clahe" and channels == 3:
        notes.append("BGR → Lab，仅处理 L 后转回 BGR")
    if key in ("hsv_mask", "tint", "backproject"):
        notes.append("转 HSV，H 为 0–179")
    if key in ("channel", "color_atlas"):
        notes.append("通道编码见算子说明")
    if key == "external_match":
        notes.append("模板也按灰度匹配")
    if key in ("sobel", "scharr", "laplacian", "frequency", "gabor", "local_std"):
        notes.append("浮点响应转换为 8 位强度")
    if key in ("retinex", "pyramid_detail"):
        notes.append("浮点差值映射到中灰两侧")
    return " · ".join(notes) or "直接使用输入通道"


@lru_cache(maxsize=128)
def op_source(key):
    source = inspect.getsource(FUNCS[key])
    return source[source.index("def ") :]


@lru_cache(maxsize=128)
def implementation(key):
    return "\n\n".join(
        [op_source(key), *(inspect.getsource(f) for f in HELPERS.get(key, ()))]
    )


def script(steps):
    """从注册函数提取实现。参数均来自校验过的原始类型，禁用步骤仅保留注释。"""
    external = any(s["enabled"] and OPS[s["op"]]["external"] for s in steps)
    masked = any(s["enabled"] and s["op"] in MASK_KEYS for s in steps)
    flag = " --template template.png" if external else ""
    if masked:
        flag += " --mask mask.png"
    header = (
        f"# OpenCV {cv2.__version__} | python lab.py input.png result.png{flag}\n"
        "# pip install opencv-python-headless==4.13.0.92 numpy Pillow\n"
    )
    functions = {}
    calls = [
        "def process(a, template_image=None):",
        "    return process_data(a, template_image)[0]",
        "",
        "def process_data(a, template_image=None):",
        "    return process_outputs(a, template_image)[:2]",
        "",
        "def process_outputs(a, template_image=None):",
        "    last_mask = None",
        "    reports = {}",
    ]
    annotation = None
    for i, step in enumerate(steps, 1):
        key = step["op"]
        primary = OPS[key]["fn"]
        if key == "register_pair" and step["params"]["model"] == "仿射":
            primary = "cv2.estimateAffine2D"
        label = f"{i}. {OPS[key]['title']} · {primary}"
        if not step["enabled"]:
            calls.append(f"    # 已跳过 {label}")
            continue
        args = ", ".join(f"{k}={v!r}" for k, v in validate(key, step["params"]).items())
        if OPS[key]["external"]:
            args += ", template_image=template_image"
        annotation = advance_annotation(annotation, key, step["params"])
        for helper in HELPERS.get(key, ()):
            functions[helper.__name__] = inspect.getsource(helper)
        functions[key] = op_source(key)
        calls.append(f"    # {label}\n    a = {key}(a{', ' if args else ''}{args})")
        if key in MEASURED:
            suffix = ", last_mask" if key in MASK_KEYS else ""
            calls.append(f"    a, reports['{i}']{suffix} = a")
            calls.append(
                f"    reports['{i}'].update(op={key!r}, params={step['params']!r})"
            )
    calls.append("    return a, reports, last_mask\n")
    return header + "\n\n".join(
        [
            inspect.getsource(runtime),
            f'CV_VERSION = "{cv2.__version__}"',
            f"NEED_TEMPLATE = {external}",
            f"HAS_MASK = {masked}",
            *functions.values(),
            "\n".join(calls),
            MAIN,
        ]
    )


def export(key, params):
    return script([{"op": key, "enabled": True, "params": params}])


@lru_cache(maxsize=128)
def calls_for(key):
    """从注册函数的真实源码提取调用表达式，界面显示与导出实现来自同一处。"""
    tree = ast.parse(
        inspect.getsource(runtime.gray) if key == "grayscale" else implementation(key)
    )
    expressions = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "cv2"
    ]
    primary = OPS[key]["fn"]
    expressions.sort(key=lambda n: (ast.unparse(n.func) != primary, n.lineno))
    return list(dict.fromkeys(ast.unparse(n) for n in expressions))
