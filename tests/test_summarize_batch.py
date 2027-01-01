import codecs
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from operators import OPS
from runtime import png

ROOT = Path(__file__).resolve().parents[1]


def run(script, *args):
    return subprocess.run([sys.executable, ROOT / script, *args], capture_output=True)


def export(manifest, target, *args):
    return run("summarize_batch.py", manifest, target, *args)


def table(path):
    assert path.read_bytes().startswith(codecs.BOM_UTF8)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def test_cli_dataset_replay(tmp_path):
    src, out = tmp_path / "输入", tmp_path / "输出"
    (src / "组").mkdir(parents=True)
    truth = np.zeros((12, 14), np.uint8)
    truth[:4, :3] = 255
    pred = np.zeros_like(truth)
    pred[2:6, :3] = 255  # tp=6, fn=6, fp=6; IoU=1/3
    ref, recipe = tmp_path / "参考.png", tmp_path / "配方.json"
    ref.write_bytes(png(truth))
    (src / "组/甲.png").write_bytes(png(pred))
    (src / "@空.png").write_bytes(png(np.zeros_like(truth)))
    (src / "损坏.png").write_bytes(b"broken")
    step = {
        "op": "mask_metrics",
        "enabled": True,
        "params": {p["key"]: p["default"] for p in OPS["mask_metrics"]["params"]},
    }
    recipe.write_text(json.dumps({"version": 1, "steps": [step]}))
    batch = ("batch.py", recipe, src, out, "--reports", "--template", ref)
    assert run(*batch).returncode == 1
    filters = ("--metric", "1:iou", "--metric", "1:precision", "--metric", "2:absent")
    first, second = tmp_path / "一次.csv", tmp_path / "再读.csv"
    manifest = out / "manifest.jsonl"
    for dest in (first, second):
        assert export(manifest, dest, *filters).returncode == 1
    assert first.read_bytes() == second.read_bytes()
    rows = table(first)
    assert len(rows) == 7
    keyed = {(r["input"], r["step"], r["field"]): r for r in rows}
    iou = keyed["组/甲.png", "1", "iou"]
    assert iou["batch_status"] == "ok" and iou["state"] == "number"
    assert float(iou["value"]) == 1 / 3
    assert float(keyed["组/甲.png", "1", "precision"]["value"]) == 0.5
    assert keyed["'@空.png", "1", "iou"]["value"] == "0.0"
    null = keyed["'@空.png", "1", "precision"]
    missing = keyed["'@空.png", "2", "absent"]
    assert (null["state"], missing["state"]) == ("null", "missing")
    assert null["value"] == missing["value"] == ""
    err = keyed["损坏.png", "", ""]
    assert (err["batch_status"], err["state"], err["value"]) == ("error", "not_run", "")
    assert err["reason"]
    assert run(*batch).returncode == 1
    dest = tmp_path / "第二清单.csv"
    assert export(out / "manifest-2.jsonl", dest, *filters).returncode == 1
    assert [(r["batch_status"], r["state"]) for r in table(dest)] == [
        ("skipped", "not_run"),
        ("error", "not_run"),
        ("skipped", "not_run"),
    ]


def dump_manifest(root, *rows):
    path = root / "manifest.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def ok(name, **kw):
    return {"input": name, "status": "ok", **kw}


def test_absent_partial_and_empty(tmp_path):
    names = ["a", "b", "c", "d", "e"]
    manifest = dump_manifest(
        tmp_path, ok("no-report"), *(ok(n, report=n + ".report.json") for n in names)
    )
    for name, data in zip(
        names,
        [None, "{", "{}", '{"0":{}}', '{"1":{"note":"text","bbox":[1,2],"offset":-3}}'],
        strict=True,
    ):
        if data is not None:
            (tmp_path / (name + ".report.json")).write_text(data)
    dest = tmp_path / "all.csv"
    assert export(manifest, dest).returncode == 1
    rows = table(dest)
    assert [r["state"] for r in rows] == [
        "not_requested",
        "report_missing",
        "report_invalid",
        "no_metrics",
        "report_invalid",
        "number",
    ]
    assert rows[-1]["value"] == "-3"
    filtered = tmp_path / "bbox.csv"
    assert export(manifest, filtered, "--metric", "1:bbox").returncode == 1
    assert table(filtered)[-1]["state"] == "non_numeric"


@pytest.mark.parametrize(
    "name,report",
    [
        ("../x", "../x.report.json"),
        ("x", "/reports/x.report.json"),
        ("x", "z.report.json"),
        ("x\\a", "x\\a.report.json"),
        ("C:x", "C:x.report.json"),
    ],
)
def test_only_expected_relative_reports(tmp_path, name, report):
    dest = tmp_path / "table.csv"
    manifest = dump_manifest(tmp_path, ok(name, report=report))
    assert export(manifest, dest).returncode == 1
    assert table(dest)[0]["state"] == "report_invalid"


@pytest.mark.parametrize("directory", [True, False])
def test_report_links(tmp_path, directory):
    results = tmp_path / "results"
    results.mkdir()
    (tmp_path / "file.report.json").write_text('{"1":{"value":42}}')
    if directory:
        name = "dir/file"
        link, target = results / "dir", tmp_path
    else:
        name = "file"
        link, target = results / "file.report.json", tmp_path / "file.report.json"
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as exc:
        pytest.skip(str(exc))
    manifest = dump_manifest(results, ok(name, report=name + ".report.json"))
    dest = tmp_path / "table.csv"
    assert export(manifest, dest).returncode == 1
    assert table(dest)[0]["state"] == "report_invalid"


def test_global_errors_preserve_outputs(tmp_path):
    manifest = dump_manifest(tmp_path, ok("x"))
    with manifest.open("a") as f:
        f.write("{\n")
    dest = tmp_path / "table.csv"
    result = export(manifest, dest)
    assert result.returncode == 2 and "第 2 行" in result.stderr.decode("utf-8")
    assert not dest.exists()
    dest.write_bytes(b"preserved")
    assert export(manifest, dest).returncode == 2
    assert dest.read_bytes() == b"preserved"
    fresh = tmp_path / "fresh.csv"
    assert export(manifest, fresh, "--metric", "0:iou").returncode == 2
    assert not fresh.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX undecodable filename")
def test_text_round_trips_and_headers(tmp_path):
    name = os.fsdecode(b"raw-\xff") + ",工件.png"
    dest = tmp_path / "table.csv"
    manifest = dump_manifest(tmp_path, ok(name, report=name + ".report.json"))
    (tmp_path / (name + ".report.json")).write_text('{"1":{"n":2}}')
    assert export(manifest, dest).returncode == 0
    assert table(dest)[0]["input"] == "raw-\\udcff,工件.png"
    empty = tmp_path / "empty.csv"
    assert export(dump_manifest(tmp_path), empty).returncode == 0
    assert table(empty) == []


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "1e1000"])
def test_invalid_numbers_even_when_filtering_other_fields(tmp_path, bad):
    manifest = dump_manifest(tmp_path, ok("x", report="x.report.json"))
    p = tmp_path / "x.report.json"
    assert export(manifest, p).returncode == 2 and not p.exists()
    p.write_text('{"1":{"n":0,"broken":' + bad + "}}")
    dest = tmp_path / "table.csv"
    assert export(manifest, dest, "--metric", "1:n").returncode == 1
    assert table(dest)[0]["state"] == "report_invalid"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("normal,工件.png", "normal,工件.png"),
        ("\u200b普通.png", "\u200b普通.png"),
        ("  plain.png", "  plain.png"),
        ("\u200b=label.png", "'\u200b=label.png"),
        ("\ufeff＋part.png", "'\ufeff＋part.png"),
        ("\u2060＠name.png", "'\u2060＠name.png"),
        ("\x1f－name.png", "'\x1f－name.png"),
        ("  \x00+label", "'  \x00+label"),
        ("\tplain", "'\tplain"),
        ("\nplain", "'\nplain"),
        ("\rplain", "'\rplain"),
        ("", ""),
    ],
)
def test_spreadsheet_text_guard_matches_browser_policy(text, expected):
    from summarize_batch import cell

    assert cell(text) == expected
    assert cell(-3.5) == -3.5 and cell(0) == 0 and cell(None) is None


def test_real_batch_unicode_filenames_and_ordinary_name_quoting(tmp_path):
    src, out = tmp_path / "input", tmp_path / "out"
    src.mkdir()
    a = np.zeros((9, 11), np.uint8)
    a[2:6, 3:8] = 255
    ref = tmp_path / "ref.png"
    ref.write_bytes(png(a))
    files = {
        "normal,工件.png": a,
        "\u200b=label.png": a,
        "＋part.png": np.zeros_like(a),
        "\u200b普通.png": a,
    }
    for name, im in files.items():
        (src / name).write_bytes(png(im))
    (src / "bad.png").write_bytes(b"bad")
    recipe = tmp_path / "recipe.json"
    step = dict(
        op="mask_metrics",
        enabled=True,
        params={p["key"]: p["default"] for p in OPS["mask_metrics"]["params"]},
    )
    recipe.write_text(json.dumps(dict(version=1, steps=[step])), encoding="utf-8")
    assert (
        run("batch.py", recipe, src, out, "--reports", "--template", ref).returncode
        == 1
    )
    manifest = out / "manifest.jsonl"
    manifest_before = manifest.read_bytes()
    assert {json.loads(line)["input"] for line in manifest_before.splitlines()} == (
        set(files) | {"bad.png"}
    )
    snapshots = {p: p.read_bytes() for p in out.glob("*.report.json")}
    dest = tmp_path / "report.csv"
    assert (
        export(
            manifest, dest, "--metric", "1:iou", "--metric", "1:precision"
        ).returncode
        == 1
    )
    rows = {(r["input"], r["field"]): r for r in table(dest)}
    assert rows["normal,工件.png", "iou"]["value"] == "1.0"
    assert rows["\u200b普通.png", "iou"]["value"] == "1.0"
    assert rows["'\u200b=label.png", "iou"]["value"] == "1.0"
    blank = rows["'＋part.png", "precision"]
    assert rows["'＋part.png", "iou"]["value"] == "0.0"
    assert blank["state"] == "null" and blank["value"] == ""
    assert rows["bad.png", ""]["state"] == "not_run"
    assert manifest.read_bytes() == manifest_before
    for p, raw in snapshots.items():
        assert p.read_bytes() == raw


@pytest.mark.parametrize(
    "invalid",
    [
        '{"1":{"n":0.1,"n":0.9}}',
        '{"1":{"n":0.1},"1":{"n":0.9}}',
        '{"1":{"n":0.1,"nested":{"x":1,"x":2}}}',
        '{"1":{"n":0.1,"\\u006e":0.9}}',
    ],
)
def test_duplicate_json_sidecar_isolated_from_valid_neighbor(tmp_path, invalid):
    manifest = dump_manifest(
        tmp_path,
        ok("before", report="before.report.json"),
        ok("duplicate", report="duplicate.report.json"),
        ok("after", report="after.report.json"),
    )
    (tmp_path / "before.report.json").write_text('{"1":{"n":-3.5,"nullable":null}}')
    bad = tmp_path / "duplicate.report.json"
    bad.write_text(invalid)
    (tmp_path / "after.report.json").write_text('{"1":{"n":0,"nullable":null}}')
    dest = tmp_path / "rows.csv"
    assert (
        export(manifest, dest, "--metric", "1:n", "--metric", "1:nullable").returncode
        == 1
    )
    rows = table(dest)
    assert [r["state"] for r in rows] == [
        "number",
        "null",
        "report_invalid",
        "number",
        "null",
    ]
    assert rows[0]["value"] == "-3.5" and rows[3]["value"] == "0"
    assert rows[1]["value"] == rows[2]["value"] == rows[4]["value"] == ""
    assert rows[2]["input"] == "duplicate" and "重复字段" in rows[2]["reason"]
    assert bad.read_text() == invalid


def test_duplicate_manifest_field_is_global_error_and_cleanup(tmp_path):
    manifest = dump_manifest(tmp_path, ok("valid"))
    with manifest.open("a", encoding="utf-8") as handle:
        handle.write('{"input":"a","input":"b","status":"ok"}\n')
    dest = tmp_path / "duplicate.csv"
    ret = export(manifest, dest)
    assert ret.returncode == 2
    assert "第 2 行" in ret.stderr.decode("utf-8") and "重复字段" in ret.stderr.decode(
        "utf-8"
    )
    assert not dest.exists()
