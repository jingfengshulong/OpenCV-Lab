"""Interoperability and rejection coverage for the Lab's opt-in packet reader."""

import base64
import io
import json
import stat
import struct
import warnings
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as server
import experiment_restore as reader
from operators import OPS
from runtime import png

client = TestClient(server.app, base_url="http://127.0.0.1", headers={"X-Lab": "1"})
route = "/api/experiment/restore"


def step(op):
    return {
        "op": op,
        "enabled": True,
        "params": {p["key"]: p["default"] for p in OPS[op]["params"]},
    }


@pytest.fixture(scope="module")
def bundle():
    a = np.arange(56 * 72, dtype=np.uint8).reshape(56, 72)
    src = client.post("/api/upload", content=png(a)).json()
    ref = client.post("/api/template", content=png(255 - a)).json()
    body = {
        "token": src["token"],
        "template": ref["token"],
        "recipe": {
            "version": 1,
            "steps": [step(n) for n in ("pair_blend", "paint_mask", "invert")],
        },
    }
    archive = client.post("/api/experiment", json=body)
    assert archive.status_code == 200
    with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
        return {name: z.read(name) for name in z.namelist()}


def packed(items, compression=0):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compression) as z:
        for name, data in items:
            z.writestr(name, data)
    return buf.getvalue()


def test_restored_pixels_and_report_equal_original(bundle):
    # Script and report are inert: workbench regenerates from the validated recipe.
    data = {
        **bundle,
        "lab.py": b"this is not executable Python",
        "report.json": b"not parsed",
    }
    res = client.post(route, content=packed(data.items()))
    assert res.status_code == 200, res.text
    model = res.json()
    for asset, member in [("source", "input.png"), ("reference", "template.png")]:
        assert (
            base64.b64decode(model[asset]["image"]["url"].split(",")[1])
            == bundle[member]
        )
    assert model["steps"] == json.loads(bundle["recipe.json"])["steps"]
    body = {
        "token": model["source"]["token"],
        "template": model["reference"]["token"],
        "recipe": {"version": 1, "steps": model["steps"]},
        "focus": 1,
    }
    render = client.post("/api/render", json=body).json()
    for key, member in [("image", "result.png"), ("mask", "mask.png")]:
        assert base64.b64decode(render[key]["url"].split(",")[1]) == bundle[member]
    assert render["details"][1]["report"] == json.loads(bundle["report.json"])["2"]


def test_without_reference(bundle):
    data = {k: v for k, v in bundle.items() if k not in {"template.png", "mask.png"}}
    data["recipe.json"] = b'{"version":1,"steps":[]}'
    res = client.post(route, content=packed(data.items()))
    assert res.status_code == 200 and res.json()["reference"] is None


def no_change(data, status=400, **kwargs):
    before = list(server.cache), list(server.templates)
    res = client.post(route, content=data, **kwargs)
    assert res.status_code == status and res.json()["error"]
    assert before == (list(server.cache), list(server.templates))


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "unexpected",
        "path",
        "duplicate",
        "compressed",
        "symlink",
        "encrypted",
        "bad-source",
        "bad-reference",
        "missing-reference",
        "recipe",
        "duplicate-key",
        "crc",
        "truncated",
        "directory-bound",
        "count",
        "recipe-size",
        "bad-runtime",
    ],
)
def test_reject_without_publication(bundle, case):
    data = dict(bundle)
    if case == "missing":
        del data["README.txt"]
    elif case == "missing-reference":
        del data["template.png"]
    elif case in ("unexpected", "path"):
        data["another.txt" if case == "unexpected" else "extra/README.txt"] = data.pop(
            "README.txt"
        )
    elif case == "bad-source":
        data["input.png"] = b"not PNG"
    elif case == "bad-reference":
        data["template.png"] = b"\x89PNG\r\n\x1a\nnot pixels"
    elif case == "recipe":
        data["recipe.json"] = b'{"version":99,"steps":[]}'
    elif case == "duplicate-key":
        data["recipe.json"] = b'{"version":1,"steps":[],"steps":[]}'
    elif case == "recipe-size":
        data["recipe.json"] = b" " * 64001
    elif case == "bad-runtime":
        recipe = json.loads(data["recipe.json"])
        crop = step("crop")
        crop["params"].update(x=90, width=90)
        recipe["steps"].append(crop)
        data["recipe.json"] = json.dumps(recipe).encode()
    if case == "symlink":
        entry = zipfile.ZipInfo("README.txt")
        entry.external_attr = (stat.S_IFLNK | 0o644) << 16
        data[entry] = data.pop("README.txt")
    items = list(data.items())
    if case == "duplicate":
        items = [
            (("lab.py" if name == "README.txt" else name), val) for name, val in items
        ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        blob = bytearray(
            packed(items, zipfile.ZIP_DEFLATED if case == "compressed" else 0)
        )
    if case == "encrypted":
        blob[6] = 1
        i = blob.index(b"PK\x01\x02")
        blob[i + 8] = 1
    elif case == "crc":
        # Change ignored report content: its structural checksum must still agree.
        pos = blob.index(data["report.json"])
        blob[pos] ^= 1
    elif case == "truncated":
        del blob[-8:]
    elif case == "directory-bound":
        struct.pack_into("<I", blob, len(blob) - 10, 2049)
    elif case == "count":
        struct.pack_into("<HH", blob, len(blob) - 14, 10, 10)
    no_change(bytes(blob))


def test_body_and_member_caps(bundle, monkeypatch):
    data = packed(bundle.items())
    monkeypatch.setattr(server, "MAX_ZIP_BYTES", len(data) - 1)
    no_change(data, 413)
    monkeypatch.setattr(server, "MAX_ZIP_BYTES", len(data))
    monkeypatch.setitem(reader.LIMITS, "input.png", len(bundle["input.png"]) - 1)
    no_change(data)


def test_actual_body_bound_even_with_small_declared_length(bundle, monkeypatch):
    data = packed(bundle.items())
    monkeypatch.setattr(server, "MAX_ZIP_BYTES", len(data) - 1)
    no_change(data, 413, headers={"Content-Length": "10"})


def test_overlapping_restore_retries_without_mutation(bundle):
    with server.packet_gate:
        no_change(packed(bundle.items()), 429)


@pytest.mark.parametrize("hint", ["oldest", "unknown", "none"])
def test_full_restore_cache_protects_only_current_pair(bundle, hint):
    # The new entries have not yet been read, so LRU order matches insertion order.
    def fill(path, member, n):
        return [
            client.post(path, content=bundle[member]).json()["token"] for _ in range(n)
        ]

    sources = fill("/api/upload", "input.png", 4)
    refs = fill("/api/template", "template.png", server.templates.max_items)
    headers = (
        {}
        if hint == "none"
        else {
            "X-Lab-Current-Source": sources[0] if hint == "oldest" else "unknown",
            "X-Lab-Current-Reference": refs[0] if hint == "oldest" else "unknown",
        }
    )
    no_change(b"not a packet", headers=headers)
    response = client.post(route, content=packed(bundle.items()), headers=headers)
    assert response.status_code == 200
    result = response.json()
    for store, before, asset in [
        (server.cache, sources, "source"),
        (server.templates, refs, "reference"),
    ]:
        evicted = before[1 if hint == "oldest" else 0]
        assert list(store) == [t for t in before if t != evicted] + [
            result[asset]["token"]
        ]

    # Protection lasts for this restore only. The oldest untouched entry goes next.
    for path, member, store in [
        ("/api/upload", "input.png", server.cache),
        ("/api/template", "template.png", server.templates),
    ]:
        before = list(store)
        added = client.post(path, content=bundle[member]).json()["token"]
        assert list(store) == before[1:] + [added]
