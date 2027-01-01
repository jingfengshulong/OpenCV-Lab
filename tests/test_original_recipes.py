"""Original main-branch saved recipes, with local original demo mapping.

Fixtures contain only the JSON configurations from the exact original commit.
The base-vs-current pixel audit was performed in one environment; we don't freeze
OpenCV output hashes as universal cross-platform golden values.
"""

import base64
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app
from engine import pipeline, validate_recipe
from operators import MASK_KEYS
from runtime import png

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads(
    (ROOT / "tests/fixtures/original_recipes.json").read_text(encoding="utf-8")
)
CASES = FIXTURE["cases"]
client = TestClient(app.app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_original_recipe_import_render_and_independent_export(tmp_path, case):
    # Old JSON is independent of the current example files, including the
    # complete pre-canvas perspective schema in chart/rectify.
    old = case["recipe"]
    old_steps = validate_recipe(old)
    modern = json.loads(
        (ROOT / "recipes" / (case["name"] + ".json")).read_text(encoding="utf-8")
    )
    modern_steps = validate_recipe(modern)
    assert old_steps == modern_steps
    imported = client.post("/api/recipe", json=old)
    assert imported.status_code == 200, imported.text
    assert imported.json() == {"version": 1, "steps": old_steps}

    source = app.samples[case["sample"]]
    ref = app.references[case["reference"]][1] if case["reference"] else None
    body = {"recipe": old, "token": case["sample"], "template": case["reference"]}
    masks = [
        i
        for i, step in enumerate(old_steps)
        if step["enabled"] and step["op"] in MASK_KEYS
    ]
    if masks:
        body["focus"] = masks[-1]

    response = client.post("/api/render", json=body)
    assert response.status_code == 200, response.text
    rendered = response.json()
    assert not rendered["warning"] and rendered["code"]
    # Oracle for equivalent modern saved parameters, same environment/input.
    current_image, current_details, warning = pipeline(
        source.copy(), modern_steps, template_image=ref
    )
    assert not warning
    expected = {
        str(i + 1): part["report"]
        for i, part in enumerate(current_details)
        if "report" in part
    }
    actual = {
        str(i + 1): part["report"]
        for i, part in enumerate(rendered["details"])
        if "report" in part
    }
    assert actual == expected
    api_png = base64.b64decode(rendered["image"]["url"].split(",", 1)[1])
    np.testing.assert_array_equal(
        cv2.imdecode(np.frombuffer(api_png, np.uint8), cv2.IMREAD_UNCHANGED),
        current_image,
    )

    (tmp_path / "input.png").write_bytes(png(source))
    (tmp_path / "lab.py").write_text(rendered["code"], encoding="utf-8")
    command = [
        sys.executable,
        "-I",
        "lab.py",
        "input.png",
        "output.png",
        "--report",
        "report.json",
    ]
    if ref is not None:
        (tmp_path / "template.png").write_bytes(png(ref))
        command += ["--template", "template.png"]
    if masks:
        command += ["--mask", "mask.png"]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, timeout=45)
    np.testing.assert_array_equal(
        cv2.imread(str(tmp_path / "output.png"), cv2.IMREAD_UNCHANGED), current_image
    )
    assert (
        json.loads((tmp_path / "report.json").read_text(encoding="utf-8")) == expected
    )
    if masks:
        mask = base64.b64decode(rendered["mask"]["url"].split(",", 1)[1])
        np.testing.assert_array_equal(
            cv2.imread(str(tmp_path / "mask.png"), 0),
            cv2.imdecode(np.frombuffer(mask, np.uint8), 0),
        )


def test_frozen_original_fixture_has_20_cases_and_old_perspective_schema():
    assert FIXTURE["original_commit"] == "93f133ef92cfa49ce62cd5c81e15384f25d7331e"
    assert len(CASES) == len({c["name"] for c in CASES}) == 20
    for case in CASES:
        if case["name"] in ("chart", "rectify"):
            assert set(case["recipe"]["steps"][0]["params"]) == {
                "x1",
                "y1",
                "x2",
                "y2",
                "x3",
                "y3",
                "x4",
                "y4",
            }
