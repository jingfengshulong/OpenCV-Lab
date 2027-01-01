"""Reference lifetime, hard bounds and cross-tab isolation."""

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as server
from reference_cache import ReferenceCache
from runtime import png


def test_lru_by_count_and_idle_deadline():
    now = 0
    cache = ReferenceCache(clock=lambda: now)
    a = np.zeros((2, 3), np.uint8)
    for i in range(8):
        cache.put(str(i), a.copy())
    now = 60
    assert np.array_equal(cache.get("0"), a)
    cache.put("8", a)
    assert list(cache) == ["2", "3", "4", "5", "6", "7", "0", "8"]
    now = 7200
    assert cache.get("2") is None
    assert list(cache) == ["0", "8"]
    now += 60
    assert cache.get("0") is None
    assert not list(cache)


def test_byte_budget_multiple_victims_and_restore_protection():
    cache = ReferenceCache()
    assert cache.max_bytes == 36 * 1024**2
    cache.max_bytes = 36
    for key in "abcd":
        cache.put(
            key,
            np.zeros((3, 4), np.uint8) if key == "a" else np.zeros((2, 3), np.uint8),
        )
    cache.put("e", np.zeros((2, 4, 3), np.uint8), protect="a")
    assert list(cache) == ["a", "e"]
    with pytest.raises(ValueError, match="容量"):
        cache.put("oversize", np.zeros((7, 6), np.uint8))
    assert list(cache) == ["a", "e"]
    cache.put("f", np.zeros((1, 1), np.uint8))
    assert list(cache) == ["e", "f"]


@pytest.fixture
def api(monkeypatch):
    now = [0]
    monkeypatch.setattr(server, "templates", ReferenceCache(clock=lambda: now[0]))
    with TestClient(
        server.app, base_url="http://127.0.0.1", headers={"X-Lab": "1"}
    ) as client:
        yield client, now


def image(v):
    return png(np.full((18, 32), v, np.uint8))


def body(source, ref):
    return dict(
        token=source,
        template=ref,
        recipe=dict(
            version=1,
            steps=[
                dict(op="grayscale", enabled=True, params={}),
                dict(op="pair_diff", enabled=True, params=dict(space="灰度", gain=1)),
            ],
        ),
    )


def test_expired_fails_only_where_needed(api):
    client, now = api
    src = client.post("/api/upload", content=image(42)).json()["token"]
    ref = client.post("/api/template", content=image(10)).json()["token"]
    data = body(src, ref)
    now[0] = 7000
    data["recipe"]["steps"][1]["enabled"] = False
    assert client.post("/api/render", json=data).is_success
    now[0] = 7200
    assert client.post("/api/experiment", json=data).is_success
    assert (
        client.post("/api/recall", json=dict(token=ref, kind="template")).status_code
        == 404
    )
    data["recipe"]["steps"][1]["enabled"] = True
    for path in ("render", "experiment"):
        res = client.post("/api/" + path, json=data)
        assert res.status_code == 400 and "参考图缓存已失效" in res.json()["error"]
    for path in ("step-previews", "render"):
        res = client.post("/api/" + path, json={**data, "preview": 0})
        assert (
            res.is_success
            and "第 2 步" in res.json()["warning"]
            and "已失效" in res.json()["warning"]
        )
    res = client.post(
        "/api/gallery",
        json=dict(card="pair_diff", source="current", token=src, template=ref),
    )
    assert "参考图缓存已失效" in res.json()["error"]


@pytest.mark.parametrize(
    "path", ["render", "recall", "gallery", "experiment", "step-previews"]
)
def test_read_refreshes_only_its_reference(api, path):
    client, now = api
    src = client.post("/api/upload", content=image(42)).json()["token"]
    keys = [
        client.post("/api/template", content=image(i)).json()["token"] for i in range(2)
    ]
    now[0] = 7000
    payload = body(src, keys[0])
    if path == "recall":
        payload = dict(token=keys[0], kind="template")
    if path == "gallery":
        payload = dict(card="pair_diff", source="current", token=src, template=keys[0])
    assert client.post("/api/" + path, json=payload).is_success
    now[0] = 7200
    assert list(server.templates) == keys[:1]


def test_concurrent_tabs_keep_independent_pixels_and_reports(api):
    client, _ = api
    src = client.post("/api/upload", content=image(100)).json()["token"]

    def tab(v):
        ref = client.post("/api/template", content=image(v)).json()["token"]
        payload = body(src, ref)
        report = client.post("/api/render", json=payload).json()["details"][1]["report"]
        assert report["mae"] == 100 - v
        packet = client.post("/api/experiment", json=payload)
        with zipfile.ZipFile(io.BytesIO(packet.content)) as z:
            assert z.read("template.png") == image(v)
            assert z.read("result.png") == image(100 - v)
        return ref

    with ThreadPoolExecutor(8) as pool:
        keys = list(pool.map(tab, range(8)))
    assert len(set(keys)) == 8 and set(server.templates) == set(keys)


def test_temporary_keyed_reference_preserves_limits_and_identity(monkeypatch):
    cache = ReferenceCache()
    cache.max_bytes = 8
    a = np.zeros((2, 3), np.uint8)
    cache.put("old", a)
    missing = object()
    with monkeypatch.context() as patch:
        patch.setitem(cache, "temporary", a.copy())
        assert cache.get("old", missing) is missing
        assert np.array_equal(cache["temporary"], a)
        with pytest.raises(ValueError, match="冲突"):
            cache["temporary"] = a
        with pytest.raises(ValueError, match="容量"):
            cache["large"] = np.zeros((3, 3), np.uint8)
        assert list(cache) == ["temporary"]
    assert cache.get("temporary", missing) is missing
    with pytest.raises(KeyError):
        cache["temporary"]
