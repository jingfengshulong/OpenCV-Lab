"""Build a local, self-contained replay packet. No filenames from the request."""

import io
import json
import platform
import zipfile
from importlib.metadata import version

from engine import pipeline, script
from operators import MASK_KEYS, OPS
from runtime import MAX_BYTES, png

MAX_ZIP_BYTES = 48 * 1024**2
MAX_RECIPE_BYTES = (
    64000  # leave room for image references in the workbench render request
)


def make_packet(source, steps, reference):
    needs_ref = any(s["enabled"] and OPS[s["op"]]["external"] for s in steps)
    if needs_ref and reference is None:
        raise ValueError("配方需要参考图，请重新选择后再导出")
    masks = [i for i, s in enumerate(steps) if s["enabled"] and s["op"] in MASK_KEYS]
    buffer = io.BytesIO()

    def add(archive, name, data):
        if isinstance(data, str):
            data = data.encode("utf-8")
        # Stored entries, fixed names, no comments/extra data. Reserve 4 KiB for headers.
        if buffer.tell() + len(data) + 4096 > MAX_ZIP_BYTES:
            raise ValueError("实验包过大，请使用较小的输入图或单独保存配方和结果")
        archive.writestr(name, data)

    def source_png(a):
        data = png(a)
        if len(data) > MAX_BYTES:
            raise ValueError("无损输入 PNG 超过脚本的 12 MiB 读取上限，请缩小图像")
        return data

    def dump(obj):
        return json.dumps(
            obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )

    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        add(archive, "input.png", source_png(source))
        if needs_ref:
            add(archive, "template.png", source_png(reference))
        capture = {}
        result, details, _ = pipeline(
            source,
            steps,
            template_image=reference if needs_ref else None,
            capture=capture,
            focus=masks[-1] if masks else -1,
        )
        recipe = dump({"version": 1, "steps": steps}).encode("utf-8")
        if len(recipe) > MAX_RECIPE_BYTES:
            raise ValueError("实验包配方过大，请减少笔画或步骤")
        add(archive, "recipe.json", recipe)
        add(archive, "lab.py", script(steps))
        add(archive, "result.png", png(result))
        add(
            archive,
            "report.json",
            dump(
                {
                    str(i): d["report"]
                    for i, d in enumerate(details, 1)
                    if d.get("report")
                }
            ),
        )
        if masks:
            add(archive, "mask.png", png(capture["mask"]))
        command = "python lab.py input.png replay.png --report replay-report.json"
        if needs_ref:
            command += " --template template.png"
        if masks:
            command += " --mask replay-mask.png"
        requirements = "".join(
            f"{name}=={version(name)}\n"
            for name in ("opencv-python-headless", "numpy", "Pillow")
        )
        add(archive, "requirements.txt", requirements)
        add(
            archive,
            "README.txt",
            f"""OpenCV Lab · 本机实验包
解压到新文件夹，在该目录的 Python 环境中运行（导出环境：Python {platform.python_version()}）：
  python -m pip install -r requirements.txt
  {command}

input.png 是解码和规范化后的无损输入，不是上传文件的字节副本。
在实验台点击「恢复实验包 ZIP」可一次恢复输入、所需参考图与配方；也可单独载入 recipe.json。
result.png 是整条配方的最终结果，不是选中的中间预览。
report.json 按步骤序号记录特征，无特征时为空对象；mask.png 如存在，是最后一个启用标注步骤的二值掩码。
复跑会另存新文件；再次运行前请换用新的报告和掩码路径。不同平台的数值结果可能略有差异。
此包包含你的图片和参数；分享前请检查内容。
""",
        )
    return buffer.getvalue()
