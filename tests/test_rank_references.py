import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import rank_references as ranking
from engine import run
from operators import OPS
from runtime import decode, png

ROOT = Path(__file__).resolve().parents[1]


def recipe_file(path, key, **changes):
    recipe = {
        "version": 1,
        "steps": [
            {
                "enabled": True,
                "op": key,
                "params": {p["key"]: p["default"] for p in OPS[key]["params"]}
                | changes,
            }
        ],
    }
    path.write_text(json.dumps(recipe), encoding="utf-8")
    return recipe


def save(path, a):
    path.write_bytes(png(a))


def invoke(recipe, query, refs, out, *args):
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "rank_references.py"),
            str(recipe),
            str(query),
            str(refs),
            str(out),
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_hog_cli_order_exact_report_and_failed_candidates(tmp_path):
    recipe = tmp_path / "step.json"
    expected_recipe = recipe_file(recipe, "hog_compare", cell=8, bins=6)
    query = tmp_path / "q.png"
    y, x = np.mgrid[:32, :48]
    a, b = np.uint8(x * 3), np.uint8(y * 3)
    save(query, a)
    refs = tmp_path / "refs"
    refs.mkdir()
    for name, image in (
        ("a.png", a),
        ("b.png", a),
        ("different.png", b),
        ("flat.png", np.zeros_like(a)),
        ("mismatch.png", b[:-1]),
    ):
        save(refs / name, image)
    os.link(query, refs / "self.png")
    (refs / "corrupt.png").write_bytes(b"not an image")
    (refs / "folder.png").mkdir()
    (refs / "nested").mkdir()
    save(refs / "nested" / "ignored.png", a)
    (refs / "ignored.txt").write_text("not a candidate")
    out = tmp_path / "scores.json"
    done = invoke(recipe, query, refs, out)
    assert done.returncode == 0, done.stderr
    data = json.loads(out.read_text())
    assert data["recipe"] == expected_recipe and data["query_wh"] == [48, 32]
    assert data["metric"] == "cosine_similarity" and data["order"] == "max"
    rows = data["results"]
    assert [r["reference"] for r in rows] == [
        "a.png",
        "b.png",
        "self.png",
        "different.png",
        "corrupt.png",
        "flat.png",
        "folder.png",
        "mismatch.png",
    ]
    assert [r["rank"] for r in rows] == [1, 2, 3, 4, None, None, None, None]
    assert data["counts"] == {
        "ranked": 4,
        "undefined": 1,
        "missing": 0,
        "nonfinite": 0,
        "invalid": 0,
        "error": 3,
    }
    for row in rows[:4]:
        direct = {}
        run(
            a,
            "hog_compare",
            expected_recipe["steps"][0]["params"],
            decode((refs / row["reference"]).read_bytes())[0],
            report=direct,
        )
        assert row["score"] == direct["cosine_similarity"]
        assert row["report"] == direct
    assert rows[2]["same_file_as_query"] and not rows[0]["same_file_as_query"]
    assert rows[5]["status"] == "undefined" and rows[5]["score"] is None
    assert "尺寸不同" in rows[-1]["reason"]
    data_before = out.read_bytes()
    assert invoke(recipe, query, refs, out).returncode != 0
    assert out.read_bytes() == data_before
    second = tmp_path / "l2.json"
    assert (
        invoke(recipe, query, refs, second, "--metric", "l2_distance").returncode == 0
    )
    alt = json.loads(second.read_text())
    assert alt["order"] == "min" and alt["counts"]["ranked"] == 5
    assert [r["score"] for r in alt["results"][:5]] == sorted(
        r["score"] for r in alt["results"][:5]
    )


@pytest.mark.parametrize(
    "op,field,order",
    [
        ("lbp_compare", "hellinger_distance", "min"),
        ("contour_fourier_compare", "l2_distance", "min"),
        ("shape_compare", "distance", "min"),
        ("ssim_map", "mean_ssim", "max"),
    ],
)
def test_actual_selected_operator_reports(tmp_path, op, field, order):
    query = tmp_path / "query.png"
    a = np.zeros((64, 64), np.uint8)
    cv2.rectangle(a, (10, 8), (50, 52), 255, -1)
    b = np.zeros_like(a)
    cv2.circle(b, (32, 32), 20, 255, -1)
    save(query, a)
    refs = tmp_path / "refs"
    refs.mkdir()
    save(refs / "=same.png", a)
    save(refs / "different.png", b)
    recipe = tmp_path / "step.json"
    saved = recipe_file(recipe, op)
    out = tmp_path / "result.json"
    done = invoke(recipe, query, refs, out)
    assert done.returncode == 0, done.stderr
    result = json.loads(out.read_text())
    assert result["metric"] == field and result["order"] == order
    assert result["results"][0]["reference"] == "=same.png"
    for row in result["results"]:
        info = {}
        run(
            a,
            op,
            saved["steps"][0]["params"],
            decode((refs / row["reference"]).read_bytes())[0],
            report=info,
        )
        assert row["score"] == info[field] and row["report"] == info
    # JSON leaves filenames as data, without spreadsheet formula interpretation.
    assert result["results"][0]["rank"] == 1


def test_empty_and_reject_invalid_config(tmp_path):
    query = tmp_path / "q.png"
    save(query, np.zeros((32, 32), np.uint8))
    refs = tmp_path / "refs"
    refs.mkdir()
    recipe = tmp_path / "step.json"
    saved = recipe_file(recipe, "lbp_compare")
    out = tmp_path / "empty.json"
    assert invoke(recipe, query, refs, out).returncode == 0
    assert json.loads(out.read_text())["results"] == []
    for change in ["metric", "disabled", "multi", "missing_param", "single_nonpair"]:
        payload = json.loads(json.dumps(saved))
        args = []
        if change == "metric":
            args = ["--metric", "mismatch_pixels"]
        elif change == "disabled":
            payload["steps"][0]["enabled"] = False
        elif change == "multi":
            payload["steps"] *= 2
        elif change == "missing_param":
            payload["steps"][0]["params"].pop("grid")
        else:
            payload["steps"] = [{"op": "grayscale", "enabled": True, "params": {}}]
        recipe.write_text(json.dumps(payload))
        dest = tmp_path / (change + ".json")
        failed = invoke(recipe, query, refs, dest, *args)
        assert failed.returncode != 0 and not dest.exists()


def test_symlinks_sizes_and_directory_limits(tmp_path, monkeypatch):
    recipe = tmp_path / "step.json"
    recipe_file(recipe, "hog_compare")
    query = tmp_path / "query.png"
    save(query, np.tile(np.arange(32, dtype=np.uint8), (32, 1)))
    refs = tmp_path / "refs"
    refs.mkdir()
    save(refs / "ok.png", decode(query.read_bytes())[0])
    try:
        (refs / "outside.png").symlink_to(query)
        (tmp_path / "linked_dir").symlink_to(refs, target_is_directory=True)
        (tmp_path / "linked_recipe.json").symlink_to(recipe)
    except OSError:
        pytest.skip("symlinks not permitted")
    (refs / "oversize.png").touch()
    with (refs / "oversize.png").open("r+b") as f:
        f.truncate(12 * 1024**2 + 1)
    data = ranking.rank_references(recipe, query, refs)
    rows = {r["reference"]: r for r in data["results"]}
    assert rows["ok.png"]["status"] == "ranked"
    assert (
        rows["outside.png"]["status"] == "error"
        and "链接" in rows["outside.png"]["reason"]
    )
    assert (
        rows["oversize.png"]["status"] == "error"
        and "12 MiB" in rows["oversize.png"]["reason"]
    )
    filtered = ranking.rank_references(recipe, query, refs, exclude_query_copies=True)
    filtered_rows = {r["reference"]: r for r in filtered["results"]}
    assert filtered_rows["ok.png"]["reason"] == "identical_query_bytes"
    for invalid in ("outside.png", "oversize.png"):
        assert filtered_rows[invalid] == rows[invalid]
    with pytest.raises(ValueError, match="链接|重定向"):
        ranking.rank_references(recipe, query, tmp_path / "linked_dir")
    with pytest.raises(ValueError, match="链接"):
        ranking.rank_references(tmp_path / "linked_recipe.json", query, refs)
    with pytest.raises(ValueError, match="查询图"):
        ranking.rank_references(recipe, refs / "outside.png", refs)
    sentinel = tmp_path / "sentinel.json"
    sentinel.write_text("keep")
    output = tmp_path / "linked_out.json"
    output.symlink_to(sentinel)
    assert (
        invoke(recipe, query, refs, output).returncode != 0
        and sentinel.read_text() == "keep"
    )
    monkeypatch.setattr(ranking, "MAX_CANDIDATES", 2)
    with pytest.raises(ValueError, match="256 张"):
        ranking.rank_references(recipe, query, refs)
    with pytest.raises(ValueError, match="256 张"):
        ranking.rank_references(recipe, query, refs, exclude_query_copies=True)
    monkeypatch.setattr(ranking, "MAX_CANDIDATES", 20)
    monkeypatch.setattr(ranking, "MAX_DIRECTORY_ENTRIES", 2)
    with pytest.raises(ValueError, match="4096"):
        ranking.rank_references(recipe, query, refs)


def test_missing_nonfinite_invalid_scores_not_ranked(tmp_path, monkeypatch):
    recipe = tmp_path / "step.json"
    recipe_file(recipe, "hog_compare")
    query = tmp_path / "q.png"
    save(query, np.zeros((32, 32), np.uint8))
    refs = tmp_path / "refs"
    refs.mkdir()
    reports = [
        {},
        {"cosine_similarity": None},
        {"cosine_similarity": float("inf")},
        {"cosine_similarity": True},
        {"cosine_similarity": 0.0},
    ]
    for i in range(len(reports)):
        save(refs / f"{i}.png", np.zeros((32, 32), np.uint8))
    iterator = iter(reports)

    def fake(a, key, params, ref, report):
        report.update(next(iterator))

    monkeypatch.setattr(ranking, "run", fake)
    data = ranking.rank_references(recipe, query, refs)
    assert [r["status"] for r in data["results"]] == [
        "ranked",
        "missing",
        "undefined",
        "nonfinite",
        "invalid",
    ]
    assert data["results"][0]["score"] == 0
    assert data["results"][3]["report"]["cosine_similarity"] is None
    json.dumps(data, allow_nan=False)


def test_contact_sheet_cli_same_json_top_k_and_pixels(tmp_path):
    from ranking_sheet import BG, CELL_H, CELL_W, HEADER_H, THUMB_H, THUMB_W, thumbnail

    recipe, query = tmp_path / "step.json", tmp_path / "查询.png"
    recipe_file(recipe, "hog_compare", cell=8, bins=6)
    y, x = np.mgrid[:32, :48]
    a, b = np.uint8(x * 3), np.uint8(y * 3)
    save(query, a)
    refs = tmp_path / "refs"
    refs.mkdir()
    # Better candidates arrive later in the scan order. Tie names stay ordered.
    for name, image in (
        ("a-different.png", b),
        ("b-tie.png", a),
        ("z-tie.png", a),
        ("参考图.png", a),
        ("flat.png", np.zeros_like(a)),
        ("bad-size.png", b[:-1]),
    ):
        save(refs / name, image)
    (refs / "corrupt.png").write_bytes(b"not a picture")
    first = tmp_path / "plain.json"
    assert invoke(recipe, query, refs, first).returncode == 0
    for name in ("one", "two"):
        out, pic = tmp_path / (name + ".json"), tmp_path / (name + ".png")
        receipt = invoke(recipe, query, refs, out, "--sheet", str(pic), "--top-k", "2")
        assert receipt.returncode == 0, receipt.stderr
        assert out.read_bytes() == first.read_bytes()
    assert (tmp_path / "one.png").read_bytes() == (tmp_path / "two.png").read_bytes()
    rows = json.loads(first.read_text())["results"]
    assert [r["reference"] for r in rows[:2]] == ["b-tie.png", "z-tie.png"]
    assert len(rows) == 7 and rows[2]["reference"] == "参考图.png"
    sheet = cv2.imread(str(tmp_path / "one.png"), -1)
    assert sheet.shape == (HEADER_H + CELL_H, 4 * CELL_W, 3)
    np.testing.assert_array_equal(
        sheet[29 : 29 + THUMB_H, 12 : 12 + THUMB_W], thumbnail(a)
    )
    for i in range(2):
        x = i * CELL_W + 12
        np.testing.assert_array_equal(
            sheet[HEADER_H + 28 : HEADER_H + 28 + THUMB_H, x : x + THUMB_W],
            thumbnail(a),
        )
    assert np.all(sheet[HEADER_H + 30 :, CELL_W * 2 :] == BG)
    assert json.loads(first.read_text())["counts"]["ranked"] == 4


@pytest.mark.parametrize("bad", [False, True])
def test_sheet_empty_or_all_unranked(tmp_path, bad):
    from ranking_sheet import BG, CELL_H, CELL_W, HEADER_H

    recipe, query = tmp_path / "s.json", tmp_path / "q.png"
    recipe_file(recipe, "hog_compare")
    save(query, np.zeros((32, 32), np.uint8))
    refs = tmp_path / "refs"
    refs.mkdir()
    if bad:
        save(refs / "flat.png", np.zeros((32, 32), np.uint8))
        (refs / "corrupt.png").write_bytes(b"not image")
    report, image = tmp_path / "v.json", tmp_path / "v.png"
    done = invoke(recipe, query, refs, report, "--sheet", str(image))
    assert done.returncode == 0, done.stderr
    rows = json.loads(report.read_text())
    assert rows["counts"]["ranked"] == 0 and len(rows["results"]) == (2 if bad else 0)
    a = cv2.imread(str(image), -1)
    assert a.shape == (HEADER_H + CELL_H, CELL_W * 4, 3)
    # A visible empty-result message, rather than falsely populated ranked cards.
    assert np.any(a[HEADER_H : HEADER_H + 45] != BG)
    assert np.all(a[HEADER_H + 45 :] == BG)


def test_same_decoded_thumbnails_no_reread_and_min_order(tmp_path, monkeypatch):
    from ranking_sheet import ContactSheet, thumbnail

    recipe_file(tmp_path / "s.json", "lbp_compare")
    a = np.full((32, 32), 100, np.uint8)
    save(tmp_path / "q.png", a)
    refs = tmp_path / "refs"
    refs.mkdir()
    images = [np.full((32, 32), i * 16, np.uint8) for i in range(15)]
    for i, image in enumerate(images):
        save(refs / f"{i:02d}.png", image)
    calls = []
    original = ranking.paired_image

    def read(root, relative):
        calls.append(relative.name)
        return original(root, relative)

    def fake(query, op, params, reference, report):
        idx = int(reference[0, 0]) // 16
        report["hellinger_distance"] = float(15 - idx)
        # If rendering reopens any source file, the displayed contents would differ.
        save(refs / f"{idx:02d}.png", 255 - reference)

    monkeypatch.setattr(ranking, "paired_image", read)
    monkeypatch.setattr(ranking, "run", fake)
    sheet = ContactSheet(3)
    result = ranking.rank_references(
        tmp_path / "s.json", tmp_path / "q.png", refs, sheet=sheet
    )
    assert calls == ["q.png"] + [f"{i:02d}.png" for i in range(15)]
    assert result["order"] == "min"
    assert [r["reference"] for r in result["results"][:3]] == [
        "14.png",
        "13.png",
        "12.png",
    ]
    assert len(sheet.entries) == 3
    for idx in (14, 13, 12):
        np.testing.assert_array_equal(
            sheet.entries[f"{idx:02d}.png"][1], thumbnail(images[idx])
        )
    assert sheet.render(result).startswith(b"\x89PNG")
    assert len(calls) == 16


def test_sheet_validation_group_no_overwrite(tmp_path):
    recipe, query = tmp_path / "s.json", tmp_path / "q.png"
    recipe_file(recipe, "lbp_compare")
    save(query, np.ones((32, 32), np.uint8))
    refs = tmp_path / "refs"
    refs.mkdir()
    save(refs / "a.png", np.ones((32, 32), np.uint8))
    out = tmp_path / "new.json"
    pic = tmp_path / "new.png"
    pic.write_bytes(b"sentinel")
    assert invoke(recipe, query, refs, out, "--sheet", str(pic)).returncode != 0
    assert not out.exists() and pic.read_bytes() == b"sentinel"
    pic.unlink()
    other = tmp_path / "other"
    other.mkdir()
    for args in (
        ("--top-k", "3"),
        ("--sheet", str(pic), "--top-k", "0"),
        ("--sheet", str(pic), "--top-k", "25"),
        ("--sheet", str(pic.with_suffix(".jpg"))),
        ("--sheet", str(other / "new.png")),
    ):
        assert invoke(recipe, query, refs, out, *args).returncode != 0
        assert not out.exists() and not pic.exists()
    assert (
        invoke(
            recipe, query, refs, refs / "new.json", "--sheet", str(refs / "new.png")
        ).returncode
        != 0
    )
    assert not (refs / "new.json").exists() and not (refs / "new.png").exists()
    try:
        pic.symlink_to(query)
    except OSError:
        return
    saved = query.read_bytes()
    assert invoke(recipe, query, refs, out, "--sheet", str(pic)).returncode != 0
    assert not out.exists() and query.read_bytes() == saved


def test_contact_sheet_thumbnail_aspect_bgr_and_names():
    from ranking_sheet import BG, THUMB_H, THUMB_W, filename_label, thumbnail

    a = np.full((40, 10, 3), [12, 34, 56], np.uint8)
    actual = thumbnail(a)
    assert actual.shape == (THUMB_H, THUMB_W, 3)
    width = 33
    x = (THUMB_W - width) // 2
    assert np.all(actual[:, x : x + width] == [12, 34, 56])
    assert np.all(actual[:, :x] == BG) and np.all(actual[:, x + width :] == BG)
    gray = thumbnail(np.full((10, 10), 73, np.uint8))
    assert np.all(gray[:, 34:166] == 73)
    assert filename_label("normal.png") == "normal.png"
    assert filename_label("图.png") == "Filename: see JSON"
    assert filename_label("line\nbreak.png") == "Filename: see JSON"
    assert filename_label("a" * 24 + ".png") == "a" * 20 + "..."


def test_sheet_maximum_grid_and_default_bound():
    from ranking_sheet import (
        CELL_H,
        CELL_W,
        DEFAULT_SHEET_TOP_K,
        HEADER_H,
        MAX_SHEET_TOP_K,
        ContactSheet,
    )

    assert DEFAULT_SHEET_TOP_K == 12
    sheet = ContactSheet(MAX_SHEET_TOP_K)
    image = np.full((8, 8), 40, np.uint8)
    sheet.set_query(image)
    rows = []
    for idx in range(256):
        row = dict(reference=f"{idx:03d}.png", status="ranked", score=256 - idx)
        sheet.offer(row["reference"], ranking.rank_key(row, "min"), image)
        rows.append(row)
        assert len(sheet.entries) <= 24
    rows.sort(key=lambda r: ranking.rank_key(r, "min"))
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    result = dict(
        query="query.png",
        recipe={"steps": [{"op": "lbp_compare"}]},
        metric="hellinger_distance",
        order="min",
        counts={"ranked": 256},
        results=rows,
    )
    assert set(sheet.entries) == {r["reference"] for r in rows[:24]}
    actual = cv2.imdecode(np.frombuffer(sheet.render(result), np.uint8), -1)
    assert actual.shape == (HEADER_H + CELL_H * 6, CELL_W * 4, 3)


def test_sheet_group_cleans_own_json_if_second_file_appears(tmp_path, monkeypatch):
    recipe, query = tmp_path / "s.json", tmp_path / "q.png"
    recipe_file(recipe, "lbp_compare")
    save(query, np.full((32, 32), 1, np.uint8))
    refs = tmp_path / "refs"
    refs.mkdir()
    save(refs / "a.png", np.full((32, 32), 1, np.uint8))
    out, pic = tmp_path / "new.json", tmp_path / "new.png"
    real = ranking.ContactSheet.render

    def render(self, result):
        # Simulate a file appearing between preflight and grouped exclusive writes.
        data = real(self, result)
        pic.write_bytes(b"keep")
        return data

    monkeypatch.setattr(ranking.ContactSheet, "render", render)
    with pytest.raises(SystemExit) as exc:
        ranking.main(
            [str(recipe), str(query), str(refs), str(out), "--sheet", str(pic)]
        )
    assert exc.value.code != 0
    assert not out.exists() and pic.read_bytes() == b"keep"


@pytest.mark.parametrize(
    "metric,order", [("cosine_similarity", "max"), ("l2_distance", "min")]
)
def test_exclude_query_copies_before_ranking_and_sheet(
    tmp_path, metric, order, monkeypatch
):
    from ranking_sheet import CELL_W, HEADER_H, THUMB_H, THUMB_W, thumbnail

    refs = tmp_path / "refs"
    refs.mkdir()
    recipe, query = tmp_path / "step.json", refs / "00-query.png"
    recipe_file(recipe, "hog_compare", cell=8, bins=6)
    y, x = np.mgrid[:32, :48]
    a, b = np.uint8(x * 3), np.uint8(y * 3)
    save(query, a)
    (refs / "01-copy.png").write_bytes(query.read_bytes())
    os.link(query, refs / "02-hard.png")
    (refs / "03-corrupt.png").write_bytes(b"not an image")
    save(refs / "05-other.png", b)
    # Same decoded pixels, different encoded file: must stay eligible.
    ok, bmp = cv2.imencode(".bmp", a)
    assert ok
    (refs / "04-new-format.bmp").write_bytes(bmp.tobytes())
    out, pic = tmp_path / "filtered.json", tmp_path / "top.png"
    done = invoke(
        recipe,
        query,
        refs,
        out,
        "--metric",
        metric,
        "--exclude-query-copies",
        "--sheet",
        str(pic),
        "--top-k",
        "2",
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(out.read_text())
    assert result["order"] == order and result["exclude_query_copies"] is True
    assert {k: v for k, v in result["counts"].items() if v} == {
        "ranked": 2,
        "excluded": 3,
        "error": 1,
    }
    ranked, skipped = result["results"][:2], result["results"][2:5]
    assert [(r["rank"], r["reference"]) for r in ranked] == [
        (1, "04-new-format.bmp"),
        (2, "05-other.png"),
    ]
    assert [(r["reference"], r["reason"]) for r in skipped] == [
        ("00-query.png", "same_file_as_query"),
        ("01-copy.png", "identical_query_bytes"),
        ("02-hard.png", "same_file_as_query"),
    ]
    assert all(
        r["status"] == "excluded"
        and r["rank"] is None
        and r["score"] is None
        and "report" not in r
        for r in skipped
    )
    assert result["results"][-1]["status"] == "error"
    sheet = cv2.imread(str(pic), -1)
    for i, image in enumerate([a, b]):
        x0, y0 = i * CELL_W + 12, HEADER_H + 28
        np.testing.assert_array_equal(
            sheet[y0 : y0 + THUMB_H, x0 : x0 + THUMB_W], thumbnail(image)
        )

    calls = []

    def count_run(*args, **kwargs):
        calls.append(1)
        return run(*args, **kwargs)

    monkeypatch.setattr(ranking, "run", count_run)
    assert (
        ranking.rank_references(recipe, query, refs, metric, exclude_query_copies=True)
        == result
    )
    assert len(calls) == 2
