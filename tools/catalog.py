"""从注册表生成中文算子目录。"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from operators import OPS  # noqa: E402


def catalog():
    lines = [
        "# 算子参考",
        "",
        f"共 {len(OPS)} 个算子。函数链接指向 OpenCV 4.13 官方对应分组。参数名对应配方 JSON 和导出脚本中的 Python 包装函数。",
        "",
    ]
    for cat in dict.fromkeys(o["cat"] for o in OPS.values()):
        lines.extend([f"## {cat}", ""])
        for o in OPS.values():
            if o["cat"] != cat:
                continue
            lines.extend(
                [
                    f"### {o['title']} · `{o['id']}`",
                    "",
                    f"[{o['fn']}]({o['doc']})　{o['source']} → {o['out']}",
                    "",
                    o["desc"],
                    "",
                ]
            )
            for p in o["params"]:
                if p.get("kind") == "calibration":
                    lines.append(f"- **{p['label']}** `calibration`　{p['hint']}")
                    continue
                if p.get("kind") == "strokes":
                    lines.append(
                        f"- **图上标注** `marks`　{p['hint']} 最多 100 笔、共 1800 点。"
                    )
                    continue
                values = (
                    " / ".join(p["options"])
                    if "options" in p
                    else f"{p['min']}–{p['max']}，步长 {p['step']}"
                )
                lines.append(
                    f"- **{p['label']}** `{p['key']}`　{values}，默认 {p['default']}。{p['hint']}"
                )
            if o["params"]:
                lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只比较现有目录，不写文件")
    args = parser.parse_args(argv)
    path = ROOT / "OPERATORS.md"
    expected = catalog()
    if args.check:
        if not path.is_file() or path.read_text(encoding="utf-8") != expected:
            print("OPERATORS.md 与注册表不一致，请运行 python -m tools.catalog 重建。")
            return 1
    else:
        path.write_text(expected, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
