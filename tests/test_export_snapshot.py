"""A running server's Python code and its exported scripts must stay coherent."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def source_copy(tmp_path):
    # Edit only a throwaway copy in a new interpreter, never the running suite.
    root = Path(__file__).resolve().parents[1]
    for path in root.glob("*.py"):
        shutil.copy2(path, tmp_path / path.name)
    return tmp_path


PROBE = """
import sys
from pathlib import Path

import numpy as np

import engine
from operators import OPS
from runtime import png


def edit(file, before, after):
    path = Path(file)
    source = path.read_text(encoding="utf-8")
    assert before in source
    path.write_text("# changed line offsets\\n\\n" + source.replace(before, after, 1),
                    encoding="utf-8")


old = sys.argv[1] == "old"
if old:
    # Simulate a checkout update before even the first export or code-detail request.
    edit("standard_ops.py", "def invert(a):\\n    return cv2.bitwise_not(a)",
         "def invert(a):\\n    return cv2.flip(a, 1)")
    edit("standard_ops.py", "return cv2.getStructuringElement(codes[shape], (k, k))",
         "return cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))")
    edit("runtime.py", "cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)", "cv2.extractChannel(a, 0)")
    edit("engine.py", "Prepare the main PNG first;", "Updated replay writer;")

source = np.random.default_rng(18).integers(0, 256, (49, 67, 3), dtype=np.uint8)
for key in ("invert", "morphology", "grayscale"):
    params = {p["key"]: p["default"] for p in OPS[key]["params"]}
    step = {"op": key, "enabled": True, "params": params}
    expected, _, warning = engine.pipeline(source, [step])
    assert warning is None
    script = engine.script([step])
    assert engine.op_source(key) in script
    # The script also uses the runtime and replay writer from the same startup.
    assert ("Updated replay writer;" in script) is not old
    assert ("cv2.extractChannel(a, 0)" in script) is not old
    implementation = engine.implementation(key)
    calls = engine.calls_for(key)
    if key == "invert":
        assert ("cv2.flip(a, 1)" in implementation) is not old
        assert ("cv2.bitwise_not(a)" in calls) is old
    elif key == "morphology":
        assert ("cv2.getStructuringElement(codes[shape], (k, k))" in implementation) is old
        assert ("cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))" in calls) is not old
    else:
        assert ("cv2.extractChannel(a, 0)" in calls) is not old
    namespace = {"__name__": "test"}
    exec(script, namespace)
    np.testing.assert_array_equal(namespace["process"](source), expected)
    snapshot = Path(key + ".png")
    if old:
        snapshot.write_bytes(png(expected))
        Path(key + ".py.export").write_text(script, encoding="utf-8")
    else:
        assert snapshot.read_bytes() != png(expected), key
        assert Path(key + ".py.export").read_text(encoding="utf-8") != script
"""


def test_source_updates_only_take_effect_after_restart(source_copy):
    probe = source_copy / "probe.py"
    probe.write_text(PROBE, encoding="utf-8")
    for version in ("old", "new"):
        result = subprocess.run(
            [sys.executable, "-B", str(probe), version],
            cwd=source_copy,
            text=True,
            capture_output=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_missing_source_fails_at_startup(source_copy):
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import inspect\n"
            "def unavailable(obj):\n"
            "    raise OSError('source unavailable')\n"
            "inspect.getsource = unavailable\n"
            "import engine\n",
        ],
        cwd=source_copy,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "无法读取启动时的导出源码" in result.stderr
    assert "重新启动" in result.stderr
