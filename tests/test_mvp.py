import numpy as np
from fastapi.testclient import TestClient

from app import app, sample, samples
from engine import export, run
from operators import OPS, PAIR_KEYS
from runtime import png

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"x-lab": "1"})


def defaults(key):
    return {p["key"]: p["default"] for p in OPS[key]["params"]}


def test_ops():
    for key in OPS:
        ns = {"__name__": "test"}
        exec(export(key, defaults(key)), ns)
        patch = sample[220:300, 610:720] if OPS[key]["external"] else None
        if (key in PAIR_KEYS or key in ("mask_logic", "phase_shift")) and OPS[key][
            "external"
        ]:
            patch = sample.copy()
        source = samples["lens_grid"] if key == "calibrated_lens" else sample
        a = run(source, key, defaults(key), patch)
        assert np.array_equal(ns["process"](source, patch), a), key


def test_api():
    token = client.post("/api/upload", content=png(sample)).json()["token"]
    step = {"op": "canny", "params": defaults("canny"), "enabled": True}
    body = {"token": token, "recipe": {"version": 1, "steps": [step]}}
    assert client.post("/api/render", json=body).json()["image"]["width"] == 1000
    step["params"]["high"] = 0
    assert client.post("/api/render", json=body).status_code == 400
