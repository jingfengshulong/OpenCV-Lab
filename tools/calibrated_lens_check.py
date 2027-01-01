"""Exercise the chessboard CLI → browser → recipe/PNG/report/Python round trip."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
D = "distortion_k1_k2_p1_p2_k3"


def fitted_camera(folder):
    # Synthetic observations only. No camera, network or user images required.
    k = np.array([[611.25, 0, 310.4], [0, 655.125, 231.2], [0, 0, 1]])
    d = np.array([-0.17, 0.06, 0.002, -0.003, 0.015])
    obj = np.zeros((54, 3))
    obj[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)
    rows = []
    for i, (rx, ry) in enumerate(
        [
            (0.3, -0.2),
            (-0.4, 0.25),
            (0.26, 0.38),
            (-0.31, -0.23),
            (0, 0.32),
            (-0.17, 0.41),
        ]
    ):
        xy = cv2.projectPoints(
            obj, np.array([rx, ry, i * 0.04]), np.array([-3.7, -2.5, 15.0 + i]), k, d
        )[0].reshape(-1, 2)
        name = f"private-view-{i}.png"
        report = dict(
            op="chessboard_corners",
            input_wh=[640, 480],
            pattern_inner_cols_rows=[9, 6],
            expected_corners=54,
            detected_corners=54,
            found=True,
            status="ok",
            refinement="subpixel",
            corners_xy=xy.tolist(),
        )
        filename = name + ".report.json"
        (folder / filename).write_text(json.dumps({"1": report}), encoding="utf-8")
        rows.append(json.dumps(dict(input=name, report=filename, status="ok")))
    (folder / "manifest.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "calibrate_chessboard.py"),
            "manifest.jsonl",
            "camera.json",
            "--step",
            "1",
            "--square-size",
            "20",
            "--unit",
            "mm",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    raw = json.loads((folder / "camera.json").read_text(encoding="utf-8"))
    assert len(raw["views"]) == 6 and "private-view" in str(raw)
    return {field: raw[field] for field in ["version", "input_wh", "camera_matrix", D]}


def verify(page, folder):
    model = fitted_camera(folder)
    errors, leaks = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))

    def watch(req):
        if req.method == "POST" and b"private-view" in (req.post_data_buffer or b""):
            leaks.append(req.url)

    page.on("request", watch)

    def save(button, name):
        with page.expect_download() as event:
            page.locator("#" + button).click()
        event.value.save_as(folder / name)

    def upload(data):
        page.locator("#calibrationFile").set_input_files(
            dict(name="camera.json", mimeType="application/json", buffer=data)
        )

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    page.goto(os.getenv("LAB_URL", "http://127.0.0.1:8765") + "/?demo=calibrated_lens")
    values = page.locator("#calibrationValues")
    expect(values).to_contain_text("合成示例")
    expect(page.locator("#metricTitle")).to_have_text("标定校正 · 完整 K/D")
    save("source", "input.png")
    page.locator("#calibrationFile").set_input_files(folder / "camera.json")
    expect(values).to_contain_text("配方参数")
    assert [float(s) for s in values.locator("code").all_text_contents()] == [
        model["camera_matrix"][i][j] for i, j in [(0, 0), (1, 1), (0, 2), (1, 2)]
    ] + model[D]
    page.locator("#undo").click()
    expect(values).to_contain_text("合成示例")
    page.locator("#redo").click()
    expect(values).to_contain_text("配方参数")
    # Delay validation. An edit after opening the file must win over its late reply.
    held = []
    page.route("**/api/recipe", lambda route: held.append(route), times=1)
    with page.expect_request("**/api/recipe"):
        upload(json.dumps(model | {D: [0] * 5}).encode())
    page.locator("#field-border").select_option("replicate")
    held[0].continue_()
    expect(page.locator("#calibrationStatus")).to_contain_text("工作区已变化")
    page.locator("#field-interpolation").select_option("nearest")
    expect(page.locator("#metricGrid")).to_contain_text("nearest")
    expect(page.locator("#download")).to_be_enabled()
    for bad in [
        b"{",
        json.dumps(model | {D: [0, 0, 0, 0, 1]})
        .replace("[0, 0, 0, 0, 1]", "[0, 0, 0, 0, 1e999]")
        .encode(),
        b" " * (2 * 1024**2 + 1),
        json.dumps(model | {D: [0] * 4 + [11]}).encode(),
    ]:
        upload(bad)
        expect(page.locator("#calibrationStatus")).to_contain_text("未替换")
        expect(values).to_contain_text("配方参数")
    save("save", "recipe.json")
    save("download", "web.png")
    save("saveReport", "web.json")
    page.locator("#python").click()
    save("savePy", "lab.py")
    page.locator("#close").click()
    params = dict(calibration=model, border="replicate", interpolation="nearest")
    assert read("recipe.json")["steps"] == [
        dict(op="calibrated_lens", enabled=True, params=params)
    ]
    for output in ["web.json", "lab.py", "recipe.json"]:
        assert b"private-view" not in (folder / output).read_bytes()
    subprocess.run(
        [
            sys.executable,
            "-I",
            "lab.py",
            "input.png",
            "offline.png",
            "--report",
            "offline.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "undistort_calibrated.py"),
            "camera.json",
            "input.png",
            "cli.png",
            "--border",
            "replicate",
            "--interpolation",
            "nearest",
        ],
        cwd=folder,
        check=True,
        timeout=30,
        stdout=subprocess.DEVNULL,
    )
    assert (
        (folder / "web.png").read_bytes()
        == (folder / "offline.png").read_bytes()
        == (folder / "cli.png").read_bytes()
    )
    assert (
        read("web.json") == read("offline.json")
        and read("web.json")["1"]["params"] == params
    )
    assert (folder / "web.png").read_bytes() != (folder / "input.png").read_bytes()
    page.locator("#reset").click()
    expect(values).to_contain_text("合成示例")
    page.locator("#json").set_input_files(folder / "recipe.json")
    expect(values).to_contain_text("配方参数")
    save("download", "loaded.png")
    assert (folder / "loaded.png").read_bytes() == (folder / "web.png").read_bytes()
    page.locator("#samples").select_option("sample")
    expect(page.locator("#notice")).to_contain_text("input_wh")
    for button in ["download", "python", "saveReport"]:
        expect(page.locator("#" + button)).to_be_disabled()
    page.locator("#file").set_input_files(folder / "input.png")
    expect(page.locator("#download")).to_be_enabled()
    upload(json.dumps(model | {D: [0] * 5}).encode())
    expect(page.locator("#metricNote")).to_contain_text("原样复制")
    save("download", "identity.png")
    assert (folder / "input.png").read_bytes() == (folder / "identity.png").read_bytes()
    assert not errors and not leaks, (errors, leaks)
    print(
        "Verified exact K/D, filtered metadata, rejected invalid imports, recipe reload, mismatch recovery and identity. Web/CLI/Python PNG bytes and web/Python JSON match."
    )


if __name__ == "__main__":
    expect.set_options(timeout=20000)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium")
        )
        verify(browser.new_page(), Path(tmp))
        browser.close()
        if target := os.getenv("LAB_CHECK_DIR"):
            shutil.copytree(tmp, target)
