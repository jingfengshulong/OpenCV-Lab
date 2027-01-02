import ast
import inspect
import math
from functools import lru_cache
from time import perf_counter
from types import MappingProxyType

import cv2
import numpy as np

import runtime
from mask_ops import valid_strokes
from operators import FUNCS, HELPERS, MASK_KEYS, MEASURED, OPS, TERMINAL
from undistort_calibrated import calibration_arrays


def validate(key, params):
    if type(key) is not str or key not in OPS or type(params) is not dict:
        raise ValueError("未知算子或参数格式错误")
    spec = OPS[key]["params"]
    if key == "perspective":
        # Migrate only the two complete historical schemas, not partial new ones.
        points = {"x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4"}
        if set(params) == points:
            params = {**params, "canvas": "输入尺寸", "out_w": 640, "out_h": 480}
        if set(params) == points | {"canvas", "out_w", "out_h"}:
            params = {**params, "interp": "线性", "edge": "填黑"}
    if key == "external_match" and set(params) == {"ref", "view", "minimum"}:
        params = {**params, "method": "TM_CCOEFF_NORMED"}
    if key == "corners" and set(params) == {"count", "quality", "distance"}:
        params = {**{p["key"]: p["default"] for p in spec}, **params}
    if key == "flood" and set(params) == {"x", "y", "diff"}:
        # The old operator was exactly fixed range with four-neighbor connectivity.
        params = {**params, "connect": "4", "range_mode": "固定范围"}
    if key == "rotate" and set(params) == {"angle", "scale"}:
        # Preserve the old warpAffine interpolation and border defaults.
        params = {**params, "interp": "线性", "edge": "填黑"}
    if set(params) != {p["key"] for p in spec}:
        raise ValueError("参数缺失或包含未知字段")
    for p in spec:
        v = params[p["key"]]
        if p.get("kind") == "calibration":
            calibration_arrays(v)
            continue
        if p.get("kind") == "strokes":
            valid = valid_strokes(v)
        elif "elements" in p and type(v) is list:
            k = params["k"]
            valid = (
                type(k) is int
                and len(v) == k
                and all(
                    type(row) is str and len(row) == k and set(row) <= {"0", "1"}
                    for row in v
                )
                and any("1" in row for row in v)
            )
            if not valid:
                raise ValueError(
                    "自定义结构元素须为核尺寸对应的 0/1 方阵，至少选中一格"
                )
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


def write_replay_outputs(output, result_png, companions):
    """Prepare the main PNG first; commit only after optional new files are complete."""
    import os
    import stat
    import tempfile
    from pathlib import Path

    mode = None
    if os.path.lexists(output):
        mode = output.lstat().st_mode
        if not stat.S_ISREG(mode) or not os.access(output, os.W_OK):
            raise ValueError("主结果只能覆盖可写的普通 PNG 文件")
    temp = None
    created = {}
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=".opencv-lab-", suffix=".tmp", delete=False
        ) as staged:
            temp = Path(staged.name)
            staged.write(result_png)
        if mode is not None:
            temp.chmod(stat.S_IMODE(mode) & 0o777)
        for path, data in companions:
            with path.open("xb") as stream:
                created[path] = os.fstat(stream.fileno())
                stream.write(data)
        os.replace(temp, output)
        temp = None
    except OSError:
        for path, identity in created.items():
            try:
                if os.path.samestat(identity, path.lstat()):
                    path.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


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
        companions = []
        if args.report:
            if args.report.suffix.lower() != ".json":
                raise ValueError("特征报告请使用 .json 后缀")
            companions.append((args.report, json.dumps(reports, ensure_ascii=False, allow_nan=False).encode("utf-8")))
        if HAS_MASK and args.mask:
            companions.append((args.mask, png(last_mask)))
        write_replay_outputs(args.output, png(result), companions)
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
        annotation
        and key
        in (
            "register_pair",
            "match_lines",
            "phase_shift",
            "ecc_align",
            "landmark_affine",
        )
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
        "polar_lines",
        "lsd",
        "circles",
        "measure",
        "components",
        "external_match",
        "template",
    }:
        return key
    return annotation


def pipeline(
    a,
    steps,
    preview=-1,
    template_image=None,
    *,
    capture=None,
    focus=-1,
    preview_cache=None,
    source_token=None,
    observe=None,
    reference_expired=False,
):
    """执行已校验配方。observe(i, a) 同步读取当步输出，不应保留或修改数组。"""
    if type(preview) is not int or not -1 <= preview < len(steps):
        raise ValueError("预览步骤无效")
    selected = None
    warning = None
    annotation = None
    details = []
    cache_key = None
    hit = None
    if (
        preview_cache is not None
        and type(source_token) is str
        and template_image is None
        and capture is None
        and observe is None
    ):
        cache_key = preview_cache.plan(source_token, steps, focus, preview)
    if cache_key is not None:
        hit = preview_cache.load(cache_key)
        if hit is not None:
            a, details = hit
    for i in range(len(details), len(steps)):
        step = steps[i]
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
                if reference_expired and OPS[key]["external"]:
                    raise ValueError("参考图缓存已失效，请重新上传参考图")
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
                    "conversion": conversion(
                        step, before["channels"], 1 if a.ndim == 2 else a.shape[2]
                    ),
                    "w": a.shape[1],
                    "h": a.shape[0],
                    "channels": 1 if a.ndim == 2 else a.shape[2],
                    "ms": round((perf_counter() - start) * 1000, 2),
                }
            )
            if observe is not None:
                observe(i, a)
            if cache_key is not None and i + 1 == cache_key.length:
                preview_cache.save(cache_key, a, details)
        except (ValueError, cv2.error) as exc:
            reason = (
                str(exc)
                if isinstance(exc, ValueError)
                else "OpenCV 无法处理此尺寸或参数"
            )
            message = f"第 {i + 1} 步 · {OPS[key]['title']} · {reason}"
            if selected is not None:
                warning = message
                break
            raise ValueError(message) from exc
    # An identity step can expose the immutable checkpoint, including when
    # its selected output is returned after a later step failed.
    out = a if selected is None else selected
    if hit is not None and np.shares_memory(out, hit[0]):
        out = out.copy()
    return out, details, warning


def conversion(step, channels, output_channels):
    if not step["enabled"]:
        return "已禁用，输入原样传递"
    key = step["op"]
    if key in MASK_KEYS:
        return step["params"].get("output", "修补图") + " · 独立掩码为输入尺寸 0/255"
    if key == "mask_boundary":
        return "四邻域前景内边界 · 精确欧氏距离（px） · BGR 边界叠加"
    if key == "deltae76":
        return "双图转浮点 Lab（灰度按中性 sRGB） · ΔE76 映射为单通道显示图"
    if key == "flood":
        return "按输入灰度或 BGR 各通道比较 · 输出连通区域二值掩模"
    if key == "hog_cells":
        return "灰度梯度投票 · 仅输出末步灰度方向图"
    if key == "hog_compare":
        return "双图转灰度并共同裁切 · HOG 描述子比较 · 仅输出末步灰度绝对差"
    if key == "lbp_compare":
        return "双图按灰度生成 LBP 编码 · 仅输出末步二值编码不一致图"
    if key == "ssim_map":
        return "双图转灰度 · 仅输出末步灰度局部 SSIM 图"
    if key == "histogram_match":
        if step["params"]["mode"] == "灰度":
            return "双图按灰度匹配亮度直方图 · 输出灰度"
        if channels == 3:
            return "BGR → YCrCb，仅匹配 Y 后转回 BGR · 参考彩色取 Y"
        return "输入灰度 · 参考彩色取 Y · 输出灰度"
    if key in TERMINAL:
        # A future terminal grayscale visualization must not be mislabeled BGR.
        return "按灰度提取 · 仅输出末步 " + (
            "灰度结果" if output_channels == 1 else "BGR 标记图"
        )
    if key == "phase_shift":
        return "灰度浮点去均值并补零到偶数最优尺寸 · 输入向参考平移，保留输入通道"
    if key in ("coherence", "phase_only", "dct_map"):
        return "灰度计算 · 浮点响应映射到 8 位显示"
    if key == "landmark_affine":
        return "三对点仿射 · 本步输入 → 参考画布，保留输入通道，越界填黑"
    if key == "ecc_align":
        return "双图按灰度估计 ECC · 原通道双线性插值到参考坐标，越界填黑"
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


def _snapshot_sources():
    """Capture the loaded registry's export sources before serving any requests.

    Later requests must not ask inspect for lines in files that may have been
    replaced since the Python functions were loaded (e.g. by a checkout update).
    """
    try:
        ops = {}
        helpers = {}
        helper_sources = {}
        for key, fn in FUNCS.items():
            source = inspect.getsource(fn)
            # Strip the registry decorator; helper definitions remain intact.
            ops[key] = source[source.index("def ") :]
            for helper in HELPERS.get(key, ()):
                if helper not in helper_sources:
                    helper_sources[helper] = inspect.getsource(helper)
            helpers[key] = tuple(
                (helper.__name__, helper_sources[helper])
                for helper in HELPERS.get(key, ())
            )
        return (
            MappingProxyType(ops),
            MappingProxyType(helpers),
            inspect.getsource(runtime),
            inspect.getsource(runtime.gray),
            inspect.getsource(write_replay_outputs),
        )
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "无法读取启动时的导出源码；请确保项目源码完整，停止服务后重新启动"
        ) from exc


_OP_SOURCES, _HELPER_SOURCES, _RUNTIME_SOURCE, _GRAY_SOURCE, _REPLAY_SOURCE = (
    _snapshot_sources()
)


def op_source(key):
    return _OP_SOURCES[key]


@lru_cache(maxsize=128)
def implementation(key):
    return "\n\n".join(
        [op_source(key), *(source for _, source in _HELPER_SOURCES[key])]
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
        if key == "seeded_noise" and step["params"]["mode"] == "椒盐":
            primary = "NumPy Generator.choice，不放回抽样"
        label = f"{i}. {OPS[key]['title']} · {primary}"
        if not step["enabled"]:
            calls.append(f"    # 已跳过 {label}")
            continue
        args = ", ".join(f"{k}={v!r}" for k, v in validate(key, step["params"]).items())
        if OPS[key]["external"]:
            args += ", template_image=template_image"
        annotation = advance_annotation(annotation, key, step["params"])
        for name, source in _HELPER_SOURCES[key]:
            functions[name] = source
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
            _RUNTIME_SOURCE,
            _REPLAY_SOURCE,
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
    tree = ast.parse(_GRAY_SOURCE if key == "grayscale" else implementation(key))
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
