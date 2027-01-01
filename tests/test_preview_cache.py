import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as server
import engine
from operators import OPS
from preview_cache import PreviewCache
from reference_cache import ReferenceCache
from runtime import png

client = TestClient(
    server.app, base_url="http://127.0.0.1:8765", headers={"x-lab": "1"}
)


def step(key, **changes):
    params = {p["key"]: p["default"] for p in OPS[key]["params"]}
    return {"op": key, "enabled": True, "params": {**params, **changes}}


def body(token, steps=None, **options):
    if steps is None:
        steps = [step("median"), step("gaussian"), step("canny")]
    return {
        "token": token,
        "recipe": {"version": 1, "steps": steps},
        "focus": len(steps) - 1,
        **options,
    }


def render(data):
    response = client.post("/api/render", json=data)
    assert response.status_code == 200, response.text
    return response.json()


def without_timing(payload):
    return {
        **payload,
        "ms": None,
        "details": [
            {k: v for k, v in d.items() if k not in {"ms", "cached"}}
            for d in payload["details"]
        ],
    }


@pytest.fixture
def workspace(monkeypatch):
    cache = PreviewCache()
    monkeypatch.setattr(server, "preview_cache", cache)
    pixels = np.random.default_rng(43).integers(0, 256, (96, 117, 3), dtype=np.uint8)
    return (
        cache,
        client.post("/api/upload", content=png(pixels)).json()["token"],
        pixels,
    )


@pytest.mark.parametrize(
    "prefix",
    ["grayscale", "median", "bilateral", "average", "gaussian", "binary", "canny"],
)
def test_exact_slider(workspace, monkeypatch, prefix):
    cache, token, _ = workspace
    data = body(token, [step(prefix), step("gaussian"), step("binary")])
    assert not any("cached" in d for d in render(data)["details"])
    data["recipe"]["steps"][-1]["params"]["level"] += 1
    with monkeypatch.context() as m:
        m.setattr(server, "preview_cache", None)
        oracle = render(data)
    calls = []
    real = engine.run

    def count(a, key, *args, **kwargs):
        calls.append(key)
        return real(a, key, *args, **kwargs)

    monkeypatch.setattr(engine, "run", count)
    warm = render(data)
    assert calls == ["binary"]
    assert [(d.get("cached", False), d["ms"]) for d in warm["details"][:2]] == [
        (True, 0),
        (True, 0),
    ]
    assert without_timing(warm) == without_timing(oracle)
    assert cache.entry is not None


def test_key_eviction_and_bound(workspace):
    cache, token, pixels = workspace
    data = body(token)
    render(data)
    data["recipe"]["steps"][0]["params"]["k"] = 3
    assert not any("cached" in d for d in render(data)["details"])
    other = client.post("/api/upload", content=png(255 - pixels)).json()["token"]
    assert not any("cached" in d for d in render(body(other))["details"])
    assert not any("cached" in d for d in render(data)["details"])
    assert not cache.entry.frame.flags.writeable
    # Evict an uploaded source through the real FIFO, not just the render route.
    for _ in range(4):
        assert client.post("/api/upload", content=png(pixels)).status_code == 200
    assert client.post("/api/render", json=data).status_code == 404
    assert cache.entry is None
    latest = next(reversed(server.cache))
    cache.max_bytes = pixels.nbytes - 1
    render(body(latest))
    assert cache.entry is None


def test_ineligible_paths_and_indexed_error(workspace, monkeypatch):
    _, token, _ = workspace
    render(body(token))
    disabled = [step("median"), step("gaussian"), step("canny")]
    disabled[1]["enabled"] = False
    for data in [
        body(token, thumbnail=True),
        body(token, disabled),
        body(token, [step("median"), step("gaussian"), step("paint_mask")]),
        body(
            token, [step("grayscale"), step("grayscale"), step("brisk", threshold=20)]
        ),
        body(
            token,
            [step("median"), step("gaussian"), step("canny", low=200, high=100)],
            preview=1,
        ),
    ]:
        actual = render(data)
        assert not any("cached" in d for d in actual["details"])
        if data["recipe"]["steps"][-1]["op"] == "paint_mask":
            assert actual["mask"] and actual["details"][-1]["report"]
        with monkeypatch.context() as m:
            m.setattr(server, "preview_cache", None)
            assert without_timing(actual) == without_timing(render(data))
    bad = body(
        token, [step("median"), step("gaussian"), step("canny", low=200, high=100)]
    )
    response = client.post("/api/render", json=bad)
    assert response.status_code == 400 and "第 3 步" in response.json()["error"]


@pytest.mark.parametrize(
    "key",
    [
        "equalize",
        "clahe",
        "gamma_curve",
        "contrast",
        "invert",
        "sharpen",
        "sobel",
        "resize",
    ],
)
@pytest.mark.parametrize("shape", [(37, 49), (37, 49, 3)])
@pytest.mark.parametrize(
    "as_prefix", [True, False], ids=["cached-prefix", "readonly-suffix"]
)
def test_extra_ops_are_pixel_exact_without_input_writes(key, shape, as_prefix):
    from operators import MASK_KEYS, MEASURED, TERMINAL

    assert key not in MEASURED | TERMINAL | set(MASK_KEYS)
    assert not OPS[key]["external"]
    assert engine.advance_annotation(None, key, step(key)["params"]) is None
    source = np.random.default_rng(19).integers(0, 256, shape, dtype=np.uint8)
    original = source.copy()
    source.setflags(write=False)
    cache = PreviewCache()
    # "median" preserves shape and channels so both gray/BGR branches of a
    # suffix run on the actual immutable frame returned from the cache.
    steps = [step(key), step("median")] if as_prefix else [step("median"), step(key)]
    reference, ref_details, _ = engine.pipeline(source, steps)
    engine.pipeline(source, steps, preview_cache=cache, source_token="same")
    assert cache.entry is not None
    checkpoint = cache.entry[1]
    assert not checkpoint.flags.writeable
    checkpoint_copy = checkpoint.copy()
    warm, warm_details, warning = engine.pipeline(
        source, steps, preview_cache=cache, source_token="same"
    )
    assert warning is None and [d.get("cached") for d in warm_details] == [True, None]
    np.testing.assert_array_equal(warm, reference)
    np.testing.assert_array_equal(source, original)
    np.testing.assert_array_equal(checkpoint, checkpoint_copy)
    assert without_timing({"details": warm_details}) == without_timing(
        {"details": ref_details}
    )


def test_clahe_slider_api_key_and_preview(workspace, monkeypatch):
    _, token, pixels = workspace
    steps = [step("clahe"), step("median"), step("canny")]
    data = body(token, steps)
    render(data)
    steps[-1]["params"]["low"] += 10
    warm = render(data)
    assert [d.get("cached") for d in warm["details"]] == [True, True, None]
    with monkeypatch.context() as m:
        m.setattr(server, "preview_cache", None)
        assert without_timing(warm) == without_timing(render(data))
    steps[0]["params"]["tiles"] += 1
    assert not any("cached" in d for d in render(data)["details"])
    intermediate = body(token, steps, preview=1)
    actual = render(intermediate)
    assert not any("cached" in d for d in actual["details"])
    with monkeypatch.context() as m:
        m.setattr(server, "preview_cache", None)
        assert without_timing(actual) == without_timing(render(intermediate))
    token2 = client.post("/api/upload", content=png(255 - pixels)).json()["token"]
    assert not any("cached" in d for d in render(body(token2, steps))["details"])


def test_resized_checkpoint_uses_output_bytes_and_drops_oversize_frame():
    cache = PreviewCache()
    assert cache.max_bytes == 8 * 1024**2
    source = np.zeros((1000, 1000, 3), dtype=np.uint8)
    steps = [step("resize", percent=160), step("invert")]
    engine.pipeline(source, steps, preview_cache=cache, source_token="source")
    assert cache.entry[1].nbytes == 1600**2 * 3 <= cache.max_bytes
    steps[0]["params"]["percent"] = 170  # legal image size but >8 MiB checkpoint
    out, _, _ = engine.pipeline(
        source, steps, preview_cache=cache, source_token="source"
    )
    assert out.nbytes == 1700**2 * 3 > cache.max_bytes
    assert cache.entry is None


@pytest.mark.parametrize(
    ("key", "params"),
    [
        ("guided_smooth", {"radius": 9, "border": "复制"}),
        ("psf_blur", {"mode": "散焦圆盘", "size": 13}),
        ("tone_curve", {"mode": "仅亮度 Y", "y64": 29}),
        ("otsu", {"invert": "暗"}),
        ("triangle", {"invert": "暗"}),
    ],
)
@pytest.mark.parametrize("as_prefix", [True, False])
def test_measured_slider_api(workspace, monkeypatch, key, params, as_prefix):
    from operators import MASK_KEYS, MEASURED, TERMINAL

    assert key in MEASURED and key not in set(MASK_KEYS) | TERMINAL
    assert not OPS[key]["external"]
    assert engine.advance_annotation(None, key, step(key, **params)["params"]) is None
    cache, token, _ = workspace
    measured = step(key, **params)
    steps = [measured, step("binary")] if as_prefix else [step("median"), measured]
    data = body(token, steps)
    render(data)
    checkpoint = cache.entry.frame.copy()
    if as_prefix:
        steps[1]["params"]["level"] += 12
    else:
        steps[1] = step(
            key
        )  # Recompute measured suffix with its defaults on immutable input.
    warm = render(data)
    assert [d.get("cached") for d in warm["details"]] == [True, None]
    assert warm["details"][0 if as_prefix else 1]["report"]["op"] == key
    np.testing.assert_array_equal(cache.entry.frame, checkpoint)
    with monkeypatch.context() as m:
        m.setattr(server, "preview_cache", None)
        assert without_timing(render(data)) == without_timing(warm)


def test_checkpoint_isolates_nested_reports_and_final_frame():
    src = np.arange(600, dtype=np.uint8).reshape(20, 30)
    cache = PreviewCache()
    steps = [step("tone_curve", y64=32), step("grayscale")]

    def go():
        return engine.pipeline(src, steps, preview_cache=cache, source_token="src")

    oracle, _, _ = engine.pipeline(src, steps)
    cold_out, cold, _ = go()
    cold[0]["report"]["lut"][64] = 0
    cold_out[:] = 0
    for _ in range(2):
        out, details, _ = go()
        np.testing.assert_array_equal(oracle, out)
        assert details[0]["report"]["lut"][64] == 32 and details[0]["cached"]
        assert (
            details[0]["report"]["params"]["y64"] == 32
            and details[0]["input"]["w"] == 30
        )
        details[0]["input"]["w"] = details[0]["report"]["params"]["y64"] = -1
        details[0]["report"]["lut"].clear()
        out[:] = 255
    with pytest.raises(ValueError):
        cache.entry.frame.setflags(write=True)


def test_measured_cache_budget_and_focus(workspace):
    cache, token, _ = workspace
    steps = [step("tone_curve", y64=17), step("guided_smooth"), step("binary")]
    data = body(token, steps)
    render(data)
    needed = cache.entry.payload_bytes
    assert needed > cache.entry.frame.nbytes + 256
    cache.max_bytes = needed - 1
    cache.entry = None
    render(data)
    assert cache.entry is None
    cache.max_bytes = 8 * 1024**2
    cache.max_metadata_bytes = 230
    render(data)
    assert cache.entry is None
    cache.max_metadata_bytes = 64 * 1024
    render(data)
    for focus in (-1, 1, 2):
        assert not any(
            d.get("cached") for d in render({**data, "focus": focus})["details"]
        )
    steps[0]["params"]["y64"] += 1
    assert not any(d.get("cached") for d in render(data)["details"])


def test_scan_prefix_keys_and_full_resolution(workspace, monkeypatch):
    cache, _, pixels = workspace
    large = np.tile(pixels, (2, 6, 1))  # 702 px, wider than the thumbnail.
    token = client.post("/api/upload", content=png(large)).json()["token"]
    steps = [step("tone_curve", y64=37), step("gaussian"), step("otsu")]
    full = body(token, steps, focus=1)
    scan = {k: v for k, v in full.items() if k != "focus"}
    scan.update(scanFocus=1, thumbnail=True)

    def check(data, hits):
        actual = render(data)
        assert sum(bool(d.get("cached")) for d in actual["details"]) == hits
        with monkeypatch.context() as m:
            m.setattr(server, "preview_cache", None)
            assert without_timing(actual) == without_timing(render(data))
        return actual

    check(full, 0)
    for k, sigma in [(3, 0.5), (5, 1.5), (9, 3.5)]:
        steps[1]["params"].update(k=k, sigma=sigma)
        trial = check(scan, 1)
        assert trial["image"]["width"] == 640 and trial["frame"]["width"] == 702
        assert (
            trial["stepCode"] is None and trial["details"][2]["report"]["op"] == "otsu"
        )
    assert check(full, 1)["image"]["width"] == 702
    assert cache.entry.frame.shape == large.shape
    steps[0]["params"]["y64"] += 1
    check(scan, 0)
    check({**scan, "scanFocus": 2}, 0)
    check(scan, 0)
    # No valid matching source token => fail before looking up a checkpoint.
    other = client.post("/api/upload", content=png(255 - large)).json()["token"]
    check({**scan, "token": other}, 0)
    assert (
        client.post("/api/render", json={**scan, "token": "missing"}).status_code == 404
    )
    assert client.post("/api/render", json={**scan, "token": None}).status_code == 404
    check(scan, 0)
    cache.max_bytes = cache.entry.payload_bytes - 1
    cache.entry = None
    check(scan, 0)
    assert cache.entry is None  # The 640 px display frame is never the checkpoint.


def test_ambiguous_scan_and_intermediate_warnings_are_uncached(workspace, monkeypatch):
    cache, token, _ = workspace
    steps = [step("median"), step("gaussian"), step("canny")]
    scan = body(token, steps, focus=-1, scanFocus=1, thumbnail=True)
    render(scan)
    entry = cache.entry
    assert entry and render(scan)["details"][0]["cached"]
    for opt in [
        {"scanFocus": None},
        {"scanFocus": False},
        {"scanFocus": -1},
        {"scanFocus": 0},
        {"scanFocus": 3},
        {"focus": 2},
        {"preview": 1},
    ]:
        actual = render({**scan, **opt})
        assert not any(d.get("cached") for d in actual["details"])
        assert cache.entry is entry
    steps[-1]["params"].update(low=180, high=100)
    actual = render({**scan, "preview": 1})
    assert actual["warning"] and not any(d.get("cached") for d in actual["details"])
    with monkeypatch.context() as m:
        m.setattr(server, "preview_cache", None)
        assert without_timing(actual) == without_timing(render({**scan, "preview": 1}))
    steps[-1] = step("paint_mask")
    actual = render(scan)
    assert actual["mask"] is None and not any(
        d.get("cached") for d in actual["details"]
    )


def test_intermediate_slider_real_render(workspace, monkeypatch):
    cache, token, pixels = workspace
    steps = [
        step("tone_curve", y64=34),
        step("median"),
        step("resize", percent=75),
        step("otsu"),
        step("canny"),
    ]
    data = body(token, steps, focus=2, preview=2)
    calls = []
    real_run = engine.run

    def count(frame, key, *args, **kwargs):
        calls.append(key)
        return real_run(frame, key, *args, **kwargs)

    def check(hits):
        with monkeypatch.context() as m:
            m.setattr(server, "preview_cache", None)
            oracle = render(data)
        with monkeypatch.context() as m:
            m.setattr(engine, "run", count)
            calls.clear()
            actual = render(data)
        assert without_timing(actual) == without_timing(oracle)
        assert [bool(d.get("cached")) for d in actual["details"]] == [
            i < hits for i in range(len(actual["details"]))
        ]
        assert calls == [s["op"] for s in steps[hits:]]
        return actual

    check(0)
    for pct in (50, 60, 65):
        steps[2]["params"]["percent"] = pct
        actual = check(2)
        assert actual["frame"]["channels"] == 3 and actual["details"][3]["report"]
        assert actual["previewCode"] and actual["stepCode"] and actual["code"]
    steps[-1]["params"].update(low=180, high=100)
    partial = check(2)
    assert "第 5 步" in partial["warning"] and partial["code"] is None
    assert (
        partial["previewCode"] and partial["stepCode"] and len(partial["details"]) == 4
    )
    steps[-1]["params"]["low"] = 70
    assert not check(2)["warning"]
    for focus, preview, hits in [
        (3, 2, 2),
        (1, 2, 1),
        (1, 1, 1),
        (1, -1, 1),
        (-1, 2, 2),
        (2, 0, 0),
        (0, 2, 0),
    ]:
        data.update(focus=focus, preview=preview)
        check(0)
        check(hits)
    data.update(focus=2, preview=2)
    # Re-establish then invalidate a report-producing prefix by its parameters.
    check(0)
    steps[0]["params"]["y64"] += 2
    check(0)
    check(2)
    data["token"] = client.post("/api/upload", content=png(255 - pixels)).json()[
        "token"
    ]
    check(0)
    required = cache.entry.payload_bytes
    cache.max_bytes, cache.entry = required - 1, None
    check(0)
    assert cache.entry is None
    cache.max_bytes = required
    check(0)
    assert cache.entry.payload_bytes == required
    for _ in range(4):
        client.post("/api/upload", content=png(pixels)).raise_for_status()
    assert client.post("/api/render", json=data).status_code == 404
    assert cache.entry is None


@pytest.mark.parametrize("late_error", [False, True])
def test_intermediate_identity_detaches_on_warm_return(late_error):
    source = np.arange(600, dtype=np.uint8).reshape(20, 30)
    steps = [
        step("tone_curve", y64=32),
        step("grayscale"),
        step("canny", low=170 if late_error else 50, high=100),
    ]
    cache = PreviewCache()
    opts = dict(focus=1, preview=1, source_token="src", preview_cache=cache)
    expected, _, ref_warning = engine.pipeline(source, steps, preview=1)
    engine.pipeline(source, steps, **opts)
    warm, details, warning = engine.pipeline(source, steps, **opts)
    assert (
        details[0]["cached"] and bool(warning) is late_error and warning == ref_warning
    )
    np.testing.assert_array_equal(warm, expected)
    assert warm.flags.writeable and not np.shares_memory(cache.entry.frame, warm)
    warm[:] = 0
    np.testing.assert_array_equal(cache.entry.frame, expected)


def test_intermediate_error_before_or_at_preview(workspace, monkeypatch):
    _, token, _ = workspace
    steps = [step("median"), step("canny"), step("invert")]
    for preview in (1, 2):
        data = body(token, steps, focus=1, preview=preview)
        render(data)
        steps[1]["params"].update(low=220, high=100)
        bad = client.post("/api/render", json=data)
        assert bad.status_code == 400 and "第 2 步" in bad.json()["error"]
        with monkeypatch.context() as m:
            m.setattr(server, "preview_cache", None)
            oracle = client.post("/api/render", json=data)
            assert (oracle.status_code, oracle.json()) == (bad.status_code, bad.json())
        steps[1]["params"]["low"] = 80
        assert render(data)["details"][0]["cached"]


def test_intermediate_observer_capture_and_template_bypass():
    cache = PreviewCache()
    source = np.arange(600, dtype=np.uint8).reshape(20, 30)
    steps = [step("median"), step("invert"), step("otsu")]
    opts = dict(preview=1, focus=1, preview_cache=cache, source_token="src")
    expected, _, _ = engine.pipeline(source, steps, **opts)
    entry = cache.entry
    observed = []
    for extra in [
        dict(observe=lambda i, frame: observed.append(i)),
        dict(capture={}),
        dict(template_image=source),
    ]:
        out, details, warning = engine.pipeline(source, steps, **opts, **extra)
        np.testing.assert_array_equal(out, expected)
        assert not warning and not any(d.get("cached") for d in details)
        assert cache.entry is entry
    assert observed == [0, 1, 2]


def calibration_for(w, h, distorted=True):
    return dict(
        version=1,
        input_wh=[w, h],
        camera_matrix=[
            [w * 0.85, 0, (w - 1) / 2 - 1],
            [0, w * 0.92, (h - 1) / 2 + 1],
            [0, 0, 1],
        ],
        distortion_k1_k2_p1_p2_k3=[-0.12, 0.03, 0.01, -0.005, 0.002]
        if distorted
        else [0] * 5,
    )


RECENT_CASES = [
    ("lens_correct", {"edge": "填黑"}),
    ("lens_correct", {"edge": "复制"}),
    ("lens_correct", {"k1": 0, "k2": 0, "p1": 0, "p2": 0}),
    *[
        ("calibrated_lens", {"border": border, "interpolation": interp})
        for border in ("black", "replicate")
        for interp in ("linear", "nearest")
    ],
    ("calibrated_lens", {"identity": True}),
    ("dct_restore", dict(keep_x=1, keep_y=1)),
    ("dct_restore", dict(keep_x=8, keep_y=8)),
    ("dct_restore", dict(keep_x=3, keep_y=2)),
    ("zero_crossing", {"neighbors": "水平/垂直"}),
    ("zero_crossing", {"neighbors": "含对角线"}),
    ("local_normalize", dict(k=5, sigma_floor=2, gain=48)),
    *[
        ("morph_reconstruct", {"mode": mode, "connect": connect})
        for mode in ("开重建", "闭重建")
        for connect in ("4 邻域", "8 邻域")
    ],
    ("morph_reconstruct", {"limit": 1}),
    ("morph_prominence", {"limit": 1}),
    ("detail_enhance", {"sigma": 1, "range_sigma": 0.05}),
    ("rotate", {"angle": 37, "scale": 0.85, "interp": "最近邻", "edge": "镜像"}),
    ("rotate", {"angle": -42, "scale": 1.35, "interp": "Lanczos", "edge": "循环"}),
    ("flood", {"diff": 18, "connect": "4", "range_mode": "固定范围"}),
    ("flood", {"diff": 24, "connect": "8", "range_mode": "浮动范围"}),
    ("detail_enhance", {"sigma": 42, "range_sigma": 0.35}),
    ("morph_prominence", {"mode": "暗谷 H-basin", "height": 40, "connect": "4 邻域"}),
]


@pytest.mark.parametrize("key,edits", RECENT_CASES)
@pytest.mark.parametrize("color", [False, True])
def test_recent_cache_exact_readonly_prefix_and_suffix(monkeypatch, key, edits, color):
    import copy

    w, h = 61, 47
    shape = (h, w, 3) if color else (h, w)
    original = np.random.default_rng(57).integers(0, 256, shape, dtype=np.uint8)
    # Native ops must support a truly immutable source/checkpoint buffer.
    source = np.frombuffer(original.tobytes(), np.uint8).reshape(shape)
    changes = dict(edits)
    if key == "calibrated_lens":
        changes["calibration"] = calibration_for(
            w, h, not changes.pop("identity", False)
        )
    target = step(key, **changes)
    for steps, measured_index in (
        ([target, step("invert")], 0),
        ([step("invert"), target], 1),
    ):
        cache = PreviewCache()
        oracle, oracle_details, warning = engine.pipeline(source, steps)
        assert warning is None
        real = engine.run
        calls = []

        def count(a, k, *args, **kwargs):
            calls.append(k)
            return real(a, k, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(engine, "run", count)
            cold, details, warning = engine.pipeline(
                source, steps, preview_cache=cache, source_token="audit"
            )
            assert warning is None and calls == [s["op"] for s in steps]
            assert cache.entry is not None and not cache.entry.frame.flags.writeable
            frozen = cache.entry.frame.copy()
            metadata = cache.entry.details
            assert without_timing({"details": details}) == without_timing(
                {"details": oracle_details}
            )
            np.testing.assert_array_equal(cold, oracle)
            # Only the returned report (not the saved recipe) is mutated.
            details[measured_index]["report"] = copy.deepcopy(
                details[measured_index]["report"]
            )
            details[measured_index]["report"]["params"].clear()
            cold[:] = 0
            for _ in range(2):
                calls.clear()
                out, warm, warning = engine.pipeline(
                    source, steps, preview_cache=cache, source_token="audit"
                )
                assert warning is None and calls == [steps[-1]["op"]]
                assert [bool(d.get("cached")) for d in warm] == [True, False]
                assert without_timing({"details": warm}) == without_timing(
                    {"details": oracle_details}
                )
                np.testing.assert_array_equal(out, oracle)
                np.testing.assert_array_equal(cache.entry.frame, frozen)
                assert cache.entry.details == metadata
                if measured_index == 0:
                    # Cache hits deserialize independent nested reports, including
                    # calibration matrix/D or DCT coefficient energy matrix.
                    report = warm[0]["report"]
                    for field in (
                        "camera_matrix",
                        "coefficient_energy_fraction_yx",
                        "source_to_output_2x3",
                    ):
                        if field in report:
                            report[field][0][0] = -999
                    if key == "calibrated_lens":
                        report["params"]["calibration"]["camera_matrix"][0][0] = -999
                    report["params"].clear()
                out[:] = 255
            np.testing.assert_array_equal(source, original)


def test_calibrated_nested_key_and_actual_intermediate_api(workspace, monkeypatch):
    cache, token, pixels = workspace
    # A real size-changing prefix and full calibration tied to its output.
    w, h = 88, 72  # 117x96 at 75%, existing resize rounding
    steps = [
        step("resize", percent=75),
        step("calibrated_lens", calibration=calibration_for(w, h)),
        step("dct_restore"),
    ]
    data = body(token, steps, focus=2, preview=2)
    calls = []
    real = engine.run

    def count(a, key, *args, **kwargs):
        calls.append(key)
        return real(a, key, *args, **kwargs)

    def check(expected_calls, hits):
        with monkeypatch.context() as m:
            m.setattr(server, "preview_cache", None)
            oracle = render(data)
        with monkeypatch.context() as m:
            m.setattr(engine, "run", count)
            calls.clear()
            actual = render(data)
        assert calls == expected_calls
        assert [bool(d.get("cached")) for d in actual["details"]] == [
            i < hits for i in range(len(actual["details"]))
        ]
        assert without_timing(actual) == without_timing(oracle)
        return actual

    all_ops = [s["op"] for s in steps]
    check(all_ops, 0)
    steps[2]["params"]["keep_x"] = 5
    accepted = check(["dct_restore"], 2)
    assert cache.entry.frame.shape[:2] == (h, w)
    previous = render(body(token, steps[:2], focus=-1))
    # This is exactly the on-demand step-input request used by the UI.
    with monkeypatch.context() as m:
        m.setattr(server, "preview_cache", None)
        assert previous["image"] == render(body(token, steps[:2], focus=-1))["image"]
    assert previous["image"]["width"] == accepted["details"][2]["input"]["w"] == w
    assert previous["image"]["height"] == accepted["details"][2]["input"]["h"] == h
    # The step-input request uses a different key; warm the original selection.
    check(all_ops, 0)
    before = cache.entry.key
    steps[1]["params"]["calibration"]["camera_matrix"][0][0] += 0.5
    check(all_ops, 0)
    assert cache.entry.key != before
    before = cache.entry.key
    steps[1]["params"]["calibration"]["distortion_k1_k2_p1_p2_k3"][-1] += 0.001
    check(all_ops, 0)
    assert cache.entry.key != before
    steps[2]["params"]["keep_y"] = 5
    check(["dct_restore"], 2)
    steps[0]["enabled"] = False
    # Calibrated lens refuses mismatching original size; an old resized frame
    # must never be served as the input of this disabled-prefix plan.
    failed = client.post("/api/render", json=data)
    assert failed.status_code == 400 and "第 2 步" in failed.json()["error"]
    steps[0]["enabled"] = True
    check(["dct_restore"], 2)
    other = client.post("/api/upload", content=png(255 - pixels)).json()["token"]
    data["token"] = other
    check(all_ops, 0)


def test_new_nested_metadata_budget_and_readonly_output():
    source = np.arange(31 * 43, dtype=np.uint8).reshape(31, 43)
    cache = PreviewCache()
    steps = [
        step("dct_restore"),
        step("calibrated_lens", calibration=calibration_for(43, 31, False)),
        step("grayscale"),
    ]
    opts = dict(preview_cache=cache, source_token="nested")
    oracle, oracle_details, _ = engine.pipeline(source, steps)
    engine.pipeline(source, steps, **opts)
    length = cache.entry.payload_bytes
    metadata = length - cache.entry.frame.nbytes
    assert metadata > 1024
    for limit in ("max_bytes", "max_metadata_bytes"):
        new = PreviewCache()
        setattr(new, limit, length - 1 if limit == "max_bytes" else metadata - 1)
        out, details, warning = engine.pipeline(
            source, steps, preview_cache=new, source_token="nested"
        )
        assert new.entry is None and warning is None
        np.testing.assert_array_equal(out, oracle)
        assert without_timing({"details": details}) == without_timing(
            {"details": oracle_details}
        )
    out, details, _ = engine.pipeline(source, steps, **opts)
    assert details[0]["cached"] and details[1]["cached"] and out.flags.writeable
    out[:] = 0
    again, _, _ = engine.pipeline(source, steps, **opts)
    np.testing.assert_array_equal(again, oracle)


def test_recent_overlay_reference_and_mask_intentionally_bypass(workspace, monkeypatch):
    cache, token, pixels = workspace
    data = body(token, [step("dct_restore"), step("invert")])
    render(data)
    entry = cache.entry
    refs = [
        np.zeros(pixels.shape[:2], np.uint8),
        np.full(pixels.shape[:2], 255, np.uint8),
    ]
    refs[0][:, :30] = 255
    ids = [
        client.post("/api/template", content=png(ref)).json()["token"] for ref in refs
    ]
    for recipe, reference in [
        ([step("dct_restore"), step("ellipse_fit"), step("invert")], None),
        ([step("dct_restore"), step("polar_lines"), step("invert")], None),
        *[([step("dct_restore"), step("nearest_seed")], ref) for ref in ids],
        *[
            (
                [
                    step("dct_restore"),
                    step("mask_logic", combine="仅参考", output="紧裁透明"),
                ],
                ref,
            )
            for ref in ids
        ],
        (
            [step("dct_restore"), dict(step("invert"), enabled=False), step("binary")],
            None,
        ),
    ]:
        data = body(token, recipe, template=reference)
        calls = []
        real = engine.run

        def count(a, key, *args, **kwargs):
            calls.append(key)
            return real(a, key, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(engine, "run", count)
            actual = render(data)
        assert not any(d.get("cached") for d in actual["details"])
        assert calls == [s["op"] for s in recipe if s["enabled"]]
        assert cache.entry is entry
        with monkeypatch.context() as m:
            m.setattr(server, "preview_cache", None)
            assert without_timing(actual) == without_timing(render(data))
        if recipe[-1]["op"] == "mask_logic":
            assert actual["image"]["type"] == "BGRA" and actual["mask"]


@pytest.mark.parametrize("compact", [False, True])
def test_unused_reference_cache_exact_no_lru_touch_or_expiry_change(
    workspace, monkeypatch, compact
):
    cache, token, pixels = workspace
    now = [0]
    references = ReferenceCache(clock=lambda: now[0])
    monkeypatch.setattr(server, "templates", references)
    ref = client.post("/api/template", content=png(np.zeros_like(pixels))).json()[
        "token"
    ]
    other_ref = client.post("/api/template", content=png(255 - pixels)).json()["token"]
    real_get = references.get
    reads = []

    def get(key, *args):
        reads.append(key)
        return real_get(key, *args)

    monkeypatch.setattr(references, "get", get)
    steps = [step("guided_smooth"), step("gaussian"), step("contrast", offset=0)]
    opts = dict(thumbnail=True, focus=-1, scanFocus=2) if compact else {}
    data = body(token, steps, template=ref, **opts)
    now[0] = 7100
    calls = []
    real = engine.run

    def count(a, key, *args, **kwargs):
        calls.append(key)
        return real(a, key, *args, **kwargs)

    monkeypatch.setattr(engine, "run", count)
    first = render(data)
    assert calls == [s["op"] for s in steps] and not any(
        d.get("cached") for d in first["details"]
    )
    assert cache.entry is not None and cache.entry.key.token == token
    entry = cache.entry
    # Changing an unrelated token, omitting it, or using an expired one changes
    # neither the prefix key nor its exact pixels/report. No LRU read.
    for i, ref_token in enumerate([other_ref, None, "expired-or-missing", ref], 1):
        data["template"] = ref_token
        steps[-1]["params"]["offset"] = i * 3
        calls.clear()
        live = render(data)
        assert calls == ["contrast"] and [
            bool(d.get("cached")) for d in live["details"]
        ] == [True, True, False]
        assert cache.entry is entry
        with monkeypatch.context() as m:
            m.setattr(server, "preview_cache", None)
            oracle = render(data)
        assert without_timing(live) == without_timing(oracle)
    assert not reads
    assert list(references) == [ref, other_ref]
    # Neither valid reference was renewed when it was merely selected in UI.
    now[0] = 7200
    calls.clear()
    expired_unused = render(data)
    assert calls == ["contrast"] and expired_unused["details"][0]["cached"]
    assert not reads
    assert (
        client.post("/api/recall", json=dict(kind="template", token=ref)).status_code
        == 404
    )
    assert (
        client.post(
            "/api/recall", json=dict(kind="template", token=other_ref)
        ).status_code
        == 404
    )
    assert not list(references)

    # Explicitly using the now-expired reference still fails. Disabled reference
    # steps remain ineligible (even though this recipe doesn't need the image).
    ref_step = step("pair_diff", space="灰度", gain=1)
    actual_ref = body(token, steps[:2] + [ref_step], template=ref, **opts)
    lost = client.post("/api/render", json=actual_ref)
    assert lost.status_code == 400 and "已失效" in lost.json()["error"]
    assert reads[-1] == ref and cache.entry is entry
    ref_step["enabled"] = False
    calls.clear()
    before = reads.copy()
    disabled = render(actual_ref)
    assert calls == ["guided_smooth", "gaussian"] and not any(
        d.get("cached") for d in disabled["details"]
    )
    assert reads == before and cache.entry is entry

    # A valid replacement reference's actual pair operation remains uncached and
    # renews only the reference it reads, even with an eligible single-image prefix.
    fresh = client.post("/api/template", content=png(255 - pixels)).json()["token"]
    ref_step["enabled"] = True
    actual_ref["template"] = fresh
    calls.clear()
    valid = render(actual_ref)
    assert calls == ["guided_smooth", "gaussian", "pair_diff"] and not any(
        d.get("cached") for d in valid["details"]
    )
    assert reads[-1] == fresh and cache.entry is entry
    with monkeypatch.context() as m:
        m.setattr(server, "preview_cache", None)
        assert without_timing(valid) == without_timing(render(actual_ref))

    # The source token is still the exact cache discriminator.
    new_token = client.post("/api/upload", content=png(255 - pixels)).json()["token"]
    data["token"] = new_token
    calls.clear()
    new_image = render(data)
    assert calls == ["guided_smooth", "gaussian", "contrast"]
    assert not any(d.get("cached") for d in new_image["details"])
    assert cache.entry.key.token == new_token
