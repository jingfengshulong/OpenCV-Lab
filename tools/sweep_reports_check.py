"""用合成图验证真实 Chromium 的扫描指标与 JSON/CSV 表，无需下载测试图。"""

import base64
import csv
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

URL = os.environ.get("LAB_URL", "http://127.0.0.1:8765").rstrip("/") + "/"


def verify(page, folder):
    errors, requests = [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda req: requests.append(req.url))
    page.goto(URL)
    page.set_default_timeout(15000)

    def ready():
        expect(page.locator("#download")).to_be_enabled()
        expect(page.locator("#notice")).to_be_hidden()

    def upload(selector, name, data):
        page.locator(selector).set_input_files(
            dict(
                name=name,
                mimeType="image/png",
                buffer=cv2.imencode(".png", data)[1].tobytes(),
            )
        )

    def table():
        with page.expect_download() as event:
            page.click("#saveTable")
        assert event.value.suggested_filename == "scan-results.json"
        dest = folder / "scan.json"
        event.value.save_as(dest)
        return json.loads(dest.read_text(encoding="utf-8"))

    def verify_csv(report):
        before = [u for u in requests if u.startswith(URL + "api/")]
        with page.expect_download() as event:
            page.click("#saveCsv")
        assert event.value.suggested_filename == "scan-results.csv"
        dest = folder / "scan.csv"
        event.value.save_as(dest)
        assert dest.read_bytes().startswith(b"\xef\xbb\xbf")
        with dest.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))

        def key(m):
            return f"metric:{m['step']}:{m['op']}:{m['field']}"

        metrics = dict.fromkeys(
            key(m) for r in report["results"] for m in r["measurements"]
        )
        for i, (r, data) in enumerate(
            zip(rows, report["results"], strict=True), start=1
        ):
            assert list(r) == [
                "trial",
                "scan_status",
                "planned",
                "scan_step",
                "scan_op",
                *("axis:" + a for a in report["axes"]),
                "status",
                "ms",
                "error",
                *metrics,
            ]
            assert (
                int(r["trial"]),
                r["scan_status"],
                int(r["planned"]),
                int(r["scan_step"]),
                r["scan_op"],
            ) == (
                i,
                report["status"],
                report["planned"],
                report["scanStep"],
                report["scanOp"],
            )
            assert r["status"] == data["status"] and r["error"] == data.get("error", "")
            assert (float(r["ms"]) if r["ms"] else None) == data["ms"]
            assert {a: float(r["axis:" + a]) for a in report["axes"]} == data[
                "parameters"
            ]
            observed = {key(m): m["value"] for m in data["measurements"]}
            for metric in metrics:
                if metric not in observed:
                    assert r[metric] == ""
                elif observed[metric] is None:
                    assert r[metric] == "null"
                else:
                    assert float(r[metric]) == observed[metric]
        assert [u for u in requests if u.startswith(URL + "api/")] == before

    def select_metric(field):
        label = "第 2 步 · mask_metrics · " + field
        page.select_option("#scanMetric", label=label)
        return label + "："

    # 4 cells of 400 pixels: reference foreground cells 2 and 3 (zero based).
    src = np.repeat(np.repeat(np.uint8([[0, 64], [128, 255]]), 20, 0), 20, 1)
    ref = np.repeat(np.repeat(np.uint8([[0, 0], [255, 255]]), 20, 0), 20, 1)
    ready()
    upload("#file", "levels.png", src)
    expect(page.locator("#name")).to_have_text("levels.png")
    ready()
    page.fill("#search", "全局阈值")
    page.locator('[data-library-focus="choose:binary"]').click()
    ready()
    page.fill("#search", "双图掩码评估")
    page.get_by_role("button", name="追加 双图掩码评估").click()
    upload("#templateFile", "truth.png", ref)
    expect(page.locator("#templateName")).to_contain_text("truth.png")
    ready()
    page.locator("#steps button").first.click()
    ready()
    page.click("#scan")
    page.fill("#values", "0, 64, 255")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("3 / 3 组有效")
    renders = requests.count(URL + "api/render")
    name = select_metric("iou")
    expect(page.locator(".trial .measurement")).to_have_text(
        [name + str(x) for x in (2 / 3, 1, 0)]
    )
    result = table()
    assert result["scanStep"] == 1 and result["scanOp"] == "binary"
    assert result["axes"] == ["level"] and (result["status"], result["planned"]) == (
        "complete",
        3,
    )
    assert result["axisValues"] == [[0, 64, 255]] and result["rankOrder"] is None
    assert result["baseRecipe"]["steps"][0]["params"]["level"] == 127
    assert result["baseRecipe"]["steps"][1]["op"] == "mask_metrics"
    assert result["previewStep"] is None
    assert result["metric"] == {"step": 2, "op": "mask_metrics", "field": "iou"}
    for row, threshold in zip(result["results"], (0, 64, 255), strict=True):
        assert row["status"] == "ok" and row["measurement"] == "value"
        assert row["ms"] >= 0 and row["parameters"] == {"level": threshold}
        pred, truth = src > threshold, ref > 127
        tp, fp, fn, tn = [
            int(np.count_nonzero(mask))
            for mask in (pred & truth, pred & ~truth, ~pred & truth, ~pred & ~truth)
        ]
        assert row["value"] == tp / (tp + fp + fn)
        assert {m["field"]: m["value"] for m in row["measurements"]} == dict(
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            iou=tp / (tp + fp + fn),
            dice=2 * tp / (2 * tp + fp + fn),
            precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / (tp + fn),
        )
    # Export the winning trial directly: no apply, no network request or state
    # mutation. The exact saved recipe is valid and its generated standalone
    # script reproduces the selected trial's real PNG and report.
    winning = page.locator(".trial").nth(1)
    expected = json.loads(json.dumps(result["baseRecipe"]))
    expected["steps"][0]["params"]["level"] = 64
    expected_png = base64.b64decode(
        winning.locator("img").get_attribute("src").split(",")[1]
    )
    winning.locator(".readCode").click()
    with page.expect_download() as event:
        page.click("#saveVariantRecipe")
    recipe_path = folder / "experiment-recipe.json"
    event.value.save_as(recipe_path)
    assert event.value.suggested_filename == recipe_path.name
    assert json.loads(recipe_path.read_text()) == expected
    validated = page.request.post(
        URL + "api/recipe", data=expected, headers={"X-Lab": "1"}
    )
    assert validated.status == 200 and validated.json() == expected
    with page.expect_download() as event:
        page.click("#saveVariant")
    event.value.save_as(folder / "experiment.py")
    page.click("#exitInfo")
    assert page.locator("#field-level").input_value() == "127"
    assert requests.count(URL + "api/render") == renders
    (folder / "source.png").write_bytes(cv2.imencode(".png", src)[1].tobytes())
    (folder / "reference.png").write_bytes(cv2.imencode(".png", ref)[1].tobytes())
    subprocess.run(
        [
            sys.executable,
            "-I",
            "experiment.py",
            "source.png",
            "experiment.png",
            "--template",
            "reference.png",
            "--report",
            "experiment.json",
        ],
        cwd=folder,
        check=True,
        timeout=30,
    )
    assert (folder / "experiment.png").read_bytes() == expected_png
    replay = json.loads((folder / "experiment.json").read_text())
    assert replay["2"]["iou"] == 1
    name = select_metric("precision")
    expect(page.locator(".trial .measurement").last).to_have_text(
        name + "未定义（null）"
    )
    undefined = table()["results"][-1]
    assert undefined["measurement"] == "undefined" and undefined["value"] is None
    page.locator(".trial .keepTrial").last.click()
    select_metric("tn")
    assert requests.count(URL + "api/render") == renders
    page.locator(".trial .restore").nth(1).click()
    ready()
    expect(page.locator("#field-level")).to_have_value("64")
    page.click("#undo")
    ready()
    expect(page.locator("#field-level")).to_have_value("127")
    page.click("#board")
    expect(page.locator(".stored .measurement")).to_have_text(name + "未定义（null）")
    page.locator(".stored .readCode").click()
    expect(page.locator("#variantSteps")).to_contain_text("iou：0")
    page.click("#exitInfo")
    page.click("#showScan")
    # Delay second request: stopping after one real result must export only that row.
    holds = []

    def wait_second(route):
        if route.request.post_data_json["recipe"]["steps"][0]["params"]["level"] == 64:
            holds.append(route)
        else:
            route.continue_()

    page.route("**/api/render", wait_second)
    page.fill("#values", "0,64,255")
    page.click("#startScan")
    expect(page.locator(".trial")).to_have_count(1)
    expect(page.locator("#saveTable")).to_be_disabled()
    expect(page.locator("#saveCsv")).to_be_disabled()
    page.click("#stopScan")
    select_metric("iou")
    page.select_option("#rankOrder", "high")
    expect(page.locator("#rankSummary")).to_contain_text("未完成 2")
    partial = table()
    verify_csv(partial)
    assert partial["status"] == "stopped" and partial["planned"] == 3
    assert partial["axisValues"] == [[0, 64, 255]] and partial["rankOrder"] == "high"
    assert [r["parameters"] for r in partial["results"]] == [{"level": 0}]
    assert len(holds) == 1
    holds.pop().abort()
    page.unroute("**/api/render", wait_second)
    page.fill("#values", "bad")
    page.click("#startScan")
    expect(page.locator("#saveTable")).to_be_disabled()
    expect(page.locator("#saveCsv")).to_be_disabled()
    expect(page.locator(".trial")).to_have_count(0)
    expect(page.locator("#scanMetric")).to_be_disabled()

    # Stop before any result, retaining the exact unsorted plan but no invented
    # rows. A new scan supersedes the canceled one even though the old request
    # is still held by the test harness.
    no_result = []

    def hold_first(route):
        if route.request.post_data_json["recipe"]["steps"][0]["params"]["level"] == 255:
            no_result.append(route)
        else:
            route.continue_()

    page.route("**/api/render", hold_first)
    page.fill("#values", "255,0,64")
    with page.expect_request(
        lambda r: (
            r.url == URL + "api/render"
            and r.post_data_json["recipe"]["steps"][0]["params"]["level"] == 255
        )
    ):
        page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("计算 1 / 3")
    page.click("#stopScan")
    expect(page.locator("#saveTable")).to_be_enabled()
    expect(page.locator("#saveCsv")).to_be_disabled()
    plan_only = table()
    assert plan_only["status"] == "stopped" and plan_only["planned"] == 3
    assert plan_only["axisValues"] == [[255, 0, 64]]
    assert plan_only["results"] == [] and plan_only["rankOrder"] is None
    assert plan_only["metric"] is None and len(no_result) == 1
    page.fill("#values", "64,32,0")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("3 / 3 组有效")
    newer = table()
    assert newer["axisValues"] == [[64, 32, 0]]
    assert [r["parameters"]["level"] for r in newer["results"]] == [64, 32, 0]
    no_result.pop().abort()
    page.unroute("**/api/render", hold_first)
    assert table() == newer

    # A field can be conditionally omitted; simulate one missing field only.
    def omit_one(route):
        res = route.fetch()
        data = res.json()
        if route.request.post_data_json["recipe"]["steps"][0]["params"]["level"] == 64:
            del data["details"][1]["report"]["iou"]
        route.fulfill(response=res, json=data)

    page.route("**/api/render", omit_one)
    page.fill("#values", "0,64,255")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("3 / 3 组有效")
    name = select_metric("iou")
    expect(page.locator(".trial .measurement").nth(1)).to_have_text(name + "未返回")
    missing_table = table()
    verify_csv(missing_table)
    missing = missing_table["results"][1]
    assert missing["measurement"] == "missing" and missing["value"] is None
    page.select_option("#rankOrder", "high")
    expect(page.locator("#rankSummary")).to_contain_text("未返回 1")
    page.unroute("**/api/render", omit_one)

    # Scan both mask thresholds on aligned binary images; expected IoU in grid order:
    # both foregrounds present -> 1; one empty -> 0; both empty -> undefined.
    page.click("#exitBoard")
    page.locator("#steps button").last.click()
    ready()
    page.click("#scan")
    page.select_option("#variable", "level")
    page.select_option("#variable2", "ref_level")
    page.fill("#values", "0,255")
    page.fill("#values2", "0,255")
    # Record one value, one missing field and one failed row, then stop with
    # the last request in flight. No heatmap cell or export may invent data.
    pending = []

    def incomplete_grid(route):
        params = route.request.post_data_json["recipe"]["steps"][1]["params"]
        pair = (params["level"], params["ref_level"])
        if pair == (255, 255):
            pending.append(route)
        elif pair == (255, 0):
            route.fulfill(status=503, json={"detail": "test-only unavailable"})
        elif pair == (0, 255):
            response = route.fetch()
            data = response.json()
            del data["details"][1]["report"]["iou"]
            route.fulfill(response=response, json=data)
        else:
            route.continue_()

    page.route("**/api/render", incomplete_grid)
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("计算 4 / 4")
    page.click("#stopScan")
    select_metric("iou")
    page.locator("#scanHeat summary").click()
    expect(page.locator("#heatGrid tbody td")).to_have_text(
        ["1", "未返回", "失败", "未完成"]
    )
    expect(page.locator("#heatLegend")).to_contain_text("所有有限值均为 1")
    expect(page.locator("#heatGrid tbody td").last.locator("button")).to_have_count(0)
    expect(page.locator("#heatGrid tbody button")).to_have_count(3)
    partial_grid = table()
    assert partial_grid["axisValues"] == [[0, 255], [0, 255]]
    assert partial_grid["status"] == "stopped" and partial_grid["planned"] == 4
    assert len(partial_grid["results"]) == 3 and partial_grid["rankOrder"] is None
    verify_csv(partial_grid)
    assert len(pending) == 1
    pending[0].abort()
    page.unroute("**/api/render", incomplete_grid)
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("4 / 4 组有效")
    select_metric("iou")
    page.locator("#scanHeat summary").click()

    def check_heat(report):
        cells = page.locator("#heatGrid tbody td")
        expected = [
            str(row["value"]) if row["value"] is not None else "未定义"
            for row in report["results"]
        ]
        expect(cells).to_have_text(expected)
        expect(page.locator("#heatGrid thead th")).to_have_text(
            ["行：level ／ 列：ref_level", "0", "255"]
        )
        expect(page.locator("#heatGrid tbody th")).to_have_text(["0", "255"])
        expect(page.locator("#heatGrid caption")).to_contain_text(
            report["metric"]["field"]
        )

    groups = page.locator(".trial h3").all_text_contents()
    original = table()
    assert original["axes"] == ["level", "ref_level"]
    assert (
        original["axisValues"] == [[0, 255], [0, 255]] and original["rankOrder"] is None
    )
    assert [r["value"] for r in original["results"]] == [1, 0, 0, None]
    assert page.locator("#scanRanking").is_hidden()
    seen = [u for u in requests if u.startswith(URL + "api/")]
    check_heat(original)
    select_metric("precision")
    check_heat(table())
    select_metric("iou")
    check_heat(original)
    stale_heat = page.locator(".heatCell").nth(2).element_handle()
    page.locator(".heatCell").nth(2).focus()
    page.keyboard.press("Enter")
    expect(page.locator(".trial h3").nth(2)).to_be_focused()
    expect(page.locator("#experiments")).to_be_visible()
    page.select_option("#rankOrder", "high")
    ranked = page.locator("#rankChoices button")
    expect(ranked).to_have_count(3)
    expect(ranked.first).to_contain_text(groups[0] + "：1")
    expect(page.locator("#rankSummary")).to_contain_text("未定义/非有限 1")
    select_metric("recall")
    expect(ranked).to_have_count(2)
    select_metric("iou")
    page.select_option("#rankOrder", "low")
    expect(ranked).to_have_text(
        [
            f"{i + 1}. {groups[idx]}：{value}"
            for i, (idx, value) in enumerate([(1, 0), (2, 0), (0, 1)])
        ]
    )
    assert page.locator(".trial h3").all_text_contents() == groups
    ranked_report = table()
    assert ranked_report == (original | {"rankOrder": "low"})
    verify_csv(ranked_report)
    stale = ranked.first.element_handle()
    stale_apply = page.locator(".trial .restore").first.element_handle()
    stale_details = page.locator(".trial .readCode").first.element_handle()
    stale_keep = page.locator(".trial .keepTrial").first.element_handle()
    ranked.first.click()
    expect(page.locator(".trial .restore").nth(1)).to_be_focused()
    expect(page.locator("#experiments")).to_be_visible()
    # The selected 2D winner exports both exact varied parameters and its
    # unchanged prefix; ranking itself never mutates the workspace.
    expected_grid = json.loads(json.dumps(ranked_report["baseRecipe"]))
    expected_grid["steps"][1]["params"].update(
        ranked_report["results"][1]["parameters"]
    )
    page.locator(".trial .readCode").nth(1).click()
    with page.expect_download() as event:
        page.click("#saveVariantRecipe")
    event.value.save_as(folder / "grid-winner.json")
    assert json.loads((folder / "grid-winner.json").read_text()) == expected_grid
    page.click("#exitInfo")
    assert [u for u in requests if u.startswith(URL + "api/")] == seen
    page.locator(".trial .restore").nth(1).click()
    ready()
    expect(page.locator("#field-level")).to_have_value("0")
    expect(page.locator("#field-ref_level")).to_have_value("255")
    page.click("#scan")
    expect(page.locator("#scanRanking")).to_be_hidden()
    expect(page.locator("#rankChoices button")).to_have_count(0)
    expect(page.locator("#scanHeat")).to_be_hidden()
    expect(page.locator("#heatGrid td")).to_have_count(0)
    stale_heat.evaluate("b => b.click()")
    stale.evaluate("b => b.click()")
    stale_apply.evaluate("b => b.click()")
    stale_details.evaluate("b => b.click()")
    stale_keep.evaluate("b => b.click()")
    expect(page.locator("#variantInfo")).to_be_hidden()
    expect(page.locator("#experiments")).to_be_visible()
    page.click("#exitBoard")
    upload("#file", "different.png", np.flipud(src))
    expect(page.locator("#name")).to_have_text("different.png")
    ready()
    page.click("#scan")
    stale_apply.evaluate("b => b.click()")
    expect(page.locator("#experiments")).to_be_visible()
    expect(page.locator("#rankOrder")).to_be_disabled()
    # The real final-output sweep tells the API which (nonterminal) step
    # varies. Confirm its downstream metric still reaches all three exports.
    page.goto(URL)
    ready()
    for i, title in enumerate(["灰度引导滤波", "高斯模糊", "大津法 Otsu"]):
        page.fill("#search", title)
        if not i:
            page.locator('[data-library-focus="choose:guided_smooth"]').click()
        else:
            page.get_by_role("button", name="追加 " + title, exact=True).click()
        ready()
    page.locator("#steps button").nth(1).click()
    ready()
    page.click("#scan")
    page.select_option("#variable", "k")
    page.select_option("#variable2", "sigma")
    page.fill("#values", "3,9")
    page.fill("#values2", "0.5,3.5")
    scans = []

    def collect_scan(response):
        if response.url == URL + "api/render" and response.request.post_data_json.get(
            "thumbnail"
        ):
            scans.append(response)

    page.on("response", collect_scan)
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("4 / 4 组有效")
    assert len(scans) == 4
    thresholds = []
    for i, response in enumerate(scans):
        assert response.request.post_data_json["scanFocus"] == 1
        details = response.json()["details"]
        assert not any(d.get("cached") for d in details[1:])
        if i:
            assert details[0]["cached"]
        thresholds.append(details[2]["report"]["threshold"])
    page.select_option("#scanMetric", label="第 3 步 · otsu · threshold")
    report = table()
    assert [r["value"] for r in report["results"]] == thresholds
    verify_csv(report)
    page.locator("#scanHeat summary").click()
    expect(page.locator("#heatGrid tbody td")).to_have_text(list(map(str, thresholds)))
    page.select_option("#rankOrder", "high")
    expect(page.locator("#rankChoices button")).to_have_count(3)

    # Intermediate preview exports the actual full reusable recipe, not just
    # the preview prefix. Pinning the same card preserves these exact params.
    page.click("#exitBoard")
    page.locator("#steps button").nth(1).click()
    page.click("#intermediate")
    ready()
    page.click("#scan")
    page.select_option("#variable", "k")
    page.fill("#values", "3,5,9")
    page.click("#startScan")
    expect(page.locator("#feedback")).to_contain_text("3 / 3 组有效")
    mid = table()
    assert mid["previewStep"] == 2 and mid["axisValues"] == [[3, 5, 9]]
    expected_mid = json.loads(json.dumps(mid["baseRecipe"]))
    expected_mid["steps"][1]["params"]["k"] = 3
    assert expected_mid["steps"][2]["op"] == "otsu"
    page.locator(".trial .readCode").first.click()
    expect(page.locator("#variantNote")).to_contain_text("保留其余步骤")
    assert "def otsu(" not in page.locator("#variantScript").text_content()
    with page.expect_download() as event:
        page.click("#saveVariantRecipe")
    event.value.save_as(folder / "mid.json")
    assert json.loads((folder / "mid.json").read_text()) == expected_mid
    page.click("#exitInfo")
    page.locator(".trial .keepTrial").first.click()
    page.click("#showPins")
    page.locator(".stored .readCode").last.click()
    with page.expect_download() as event:
        page.click("#saveVariantRecipe")
    event.value.save_as(folder / "pinned-mid.json")
    assert (folder / "pinned-mid.json").read_bytes() == (
        folder / "mid.json"
    ).read_bytes()
    page.click("#exitInfo")
    assert not errors, errors
    print(
        "真实阈值扫描 × 下游 IoU/Precision、全字段手算、切换无请求、快照/撤销、部分停止与缺失字段；双轴热图、误差状态、排名、稳定并列、CSV 逐格核对 JSON、无额外请求、明确应用均通过"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        verify(browser.new_page(viewport={"width": 1440, "height": 900}), Path(tmp))
        browser.close()
