"""Verify the selected-step export contract on genuinely processed input.

The existing gallery test exports full single-operator recipes from their
recommended originals. Here every selected operator instead receives the
output of a dimension-changing, enabled prefix followed by a bypassed step.
"""

import base64
import json
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app
import gallery
from operators import MASK_KEYS, MEASURED, OPS, TERMINAL
from runtime import png

client = TestClient(app.app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


def raw(frame):
    return base64.b64decode(frame["url"].split(",", 1)[1])


def defaults(key):
    return {p["key"]: p["default"] for p in OPS[key]["params"]}


def step(key, enabled=True, **updates):
    return dict(op=key, enabled=enabled, params=defaults(key) | updates)


def render(token, steps, *, reference=None, **fields):
    response = client.post(
        "/api/render",
        json=dict(
            token=token,
            template=reference,
            recipe=dict(version=1, steps=steps),
            **fields,
        ),
    )
    assert response.status_code == 200, response.text[:300]
    result = response.json()
    assert result["warning"] is None, result["warning"]
    return result


@pytest.mark.parametrize("key", OPS)
def test_full_selected_step_replay(tmp_path, key):
    card = gallery.CATALOG["cards"][key]
    recommended = app.samples[card["source"]]
    # Real uploaded source differs both in dimensions and pixels; crop its
    # left half then invert to produce the recommended input. The following
    # disabled invert must not execute and must not enter the exported script.
    source = np.concatenate((255 - recommended, recommended), axis=1)
    upload = client.post("/api/upload", content=png(source))
    assert upload.status_code == 200, upload.text[:300]
    token = upload.json()["token"]
    crop = step("crop", x=0, y=0, width=50, height=100)
    prefix = [crop, step("invert")]
    bypass = step("invert", False)
    target = step(key)
    terminal = key in TERMINAL or (
        key in MASK_KEYS
        and target["params"].get("output") in ("叠加检查", "透明抠图", "紧裁透明")
    )
    # Keep the selected step distinct from the overall recipe end.
    suffix = step("invert", not terminal)
    recipe = prefix + [bypass, target, suffix]
    focus = 3
    accepted = render(token, recipe, reference=card["ref"], focus=focus, preview=focus)
    assert len(accepted["details"]) == 5 and accepted["stepCode"] != accepted["code"]
    assert accepted["details"][focus]["input"] == dict(
        w=recommended.shape[1],
        h=recommended.shape[0],
        channels=1 if recommended.ndim == 2 else 3,
    )
    # Same prefix-only API body used by the browser's on-demand input export:
    # all steps through the last enabled predecessor, not the original or a
    # downscaled stage thumbnail. It contains no selected operator.
    fetched = render(token, prefix, reference=card["ref"])
    inp = raw(fetched["image"])
    assert inp == png(recommended)
    assert inp != raw(upload.json()["image"])
    (tmp_path / "input.png").write_bytes(inp)
    (tmp_path / "lab.py").write_text(accepted["stepCode"], encoding="utf-8")
    cmd = [
        sys.executable,
        "-I",
        "lab.py",
        "input.png",
        "result.png",
        "--report",
        "report.json",
    ]
    if OPS[key]["external"]:
        ref = client.post("/api/recall", json=dict(token=card["ref"], kind="template"))
        assert ref.status_code == 200, ref.text[:200]
        (tmp_path / "template.png").write_bytes(raw(ref.json()["image"]))
        cmd += ["--template", "template.png"]
    if key in MASK_KEYS:
        cmd += ["--mask", "mask.png"]
    completed = subprocess.run(
        cmd, cwd=tmp_path, check=True, capture_output=True, text=True, timeout=90
    )
    assert (tmp_path / "result.png").read_bytes() == raw(accepted["image"]), (
        completed.stdout
    )
    reports = json.loads((tmp_path / "report.json").read_text())
    expected = {"1": accepted["details"][focus]["report"]} if key in MEASURED else {}
    # Selected step report number becomes 1 in the genuinely single-step script.
    assert reports == expected
    if key in MASK_KEYS:
        assert (tmp_path / "mask.png").read_bytes() == raw(accepted["mask"])
    else:
        assert accepted["mask"] is None


def test_disabled_and_failed_selected_steps_never_offer_script():
    token = "shapes"
    steps = [step("invert"), step("invert", False)]
    result = render(token, steps, focus=1, preview=1)
    assert result["stepCode"] is None
    # Invalid prefix fails the request; it cannot return the original source
    # or an unrelated successful script as selected-step input.
    missing = [step("mask_logic"), step("invert")]
    failed = client.post(
        "/api/render",
        json=dict(token=token, focus=1, recipe=dict(version=1, steps=missing)),
    )
    assert failed.status_code >= 400 and "stepCode" not in failed.json()
    # A later failing step can preserve a successful *selected* preview,
    # but a not-yet-executed focus is never exported.
    result = client.post(
        "/api/render",
        json=dict(
            token=token,
            focus=1,
            preview=0,
            recipe=dict(version=1, steps=[step("invert"), step("mask_logic")]),
        ),
    )
    assert result.status_code == 200
    body = result.json()
    assert body["warning"] and body["stepCode"] is None and len(body["details"]) == 1
