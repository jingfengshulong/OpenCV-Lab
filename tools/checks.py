"""Run offline development checks in the current project environment."""

import argparse
import shutil
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run registry contracts and runner tests instead of the full pytest suite",
    )
    quick = parser.parse_args(argv).quick
    py = [sys.executable, "-m"]
    pytest = [*py, "pytest", "-q"]
    if quick:
        pytest += [
            "tests/test_registry.py::test_registry",
            "tests/test_checks.py",
            "tests/test_check_docs.py",
        ]
    node = shutil.which("node")
    js = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "tools").glob("*.test.js"))]
    ruff = [*py, "ruff"] if find_spec("ruff") else []
    if not ruff and (exe := shutil.which("ruff")):
        ruff = [exe]
    steps = [
        ("operator catalog", [*py, "tools.catalog", "--check"], ""),
        ("local documentation links", [*py, "tools.check_docs"], ""),
        ("pytest (quick subset)" if quick else "pytest (full)", pytest, ""),
        (
            "Node unit tests",
            [node, "--test", *js] if node and js else [],
            "node not on PATH" if not node else "",
        ),
        ("Ruff lint", [*ruff, "check", "."] if ruff else [], "ruff not installed"),
        (
            "Ruff format",
            [*ruff, "format", "--check", "."] if ruff else [],
            "ruff not installed",
        ),
    ]
    results = []
    for name, command, missing in steps:
        start = time.perf_counter()
        if not command:
            status, detail = ("SKIP", missing) if missing else ("FAIL", "no JS tests")
        else:
            print(f"\n> {name}", flush=True)
            try:
                code = subprocess.run(command, cwd=ROOT, check=False).returncode
                status, detail = ("PASS", "") if code == 0 else ("FAIL", f"exit {code}")
            except OSError as exc:
                status, detail = "FAIL", str(exc)
        results.append((status, name, time.perf_counter() - start, detail))
    print("\nCheck results (browser not run):")
    for status, name, elapsed, detail in results:
        print(f"{status:4} {elapsed:6.2f}s  {name}" + (f": {detail}" if detail else ""))
    return int(any(status == "FAIL" for status, *_ in results))


if __name__ == "__main__":
    sys.exit(main())
