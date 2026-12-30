import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app
from engine import run
from runtime import png

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"x-lab": "1"})


def test_access():
    assert client.get("/", headers={"host": "example.org"}).status_code == 400
    assert (
        client.post(
            "/api/upload", content=b"bad", headers={"origin": "https://example.org"}
        ).status_code
        == 403
    )
    assert (
        client.post("/api/upload", content=b"bad", headers={"x-lab": ""}).status_code
        == 403
    )
    assert (
        client.post("/api/upload", content=b"a" * (12 * 1024**2 + 1)).status_code == 413
    )
    assert client.post("/api/recipe", content=b"a" * 65537).status_code == 413
    assert client.post("/api/render", json={"token": "missing"}).status_code == 404
    assert (
        client.post(
            "/api/render",
            json={
                "token": "sample",
                "recipe": {"version": 1, "steps": []},
                "preview": 0,
            },
        ).status_code
        == 400
    )


@pytest.mark.parametrize(
    "h,w,expected",
    [(1, 4096, 200), (4097, 1, 400), (2048, 2049, 400), (2048, 2048, 200)],
)
def test_image_limits(h, w, expected):
    r = client.post("/api/upload", content=png(np.zeros((h, w), np.uint8)))
    assert r.status_code == expected


@pytest.mark.parametrize("ext", [".jpg", ".webp", ".bmp", ".png"])
def test_formats(ext):
    a = np.full((41, 32, 3), 68, np.uint8)
    data = cv2.imencode(ext, a)[1].tobytes()
    assert client.post("/api/upload", content=data).json()["image"]["height"] == 41


def test_limits_after_resize():
    with pytest.raises(ValueError):
        run(
            np.zeros((1024, 1024), np.uint8),
            "resize",
            {"percent": 300, "interp": "线性"},
        )


def test_constant():
    a = np.zeros((50, 90), np.uint8)
    with pytest.raises(ValueError, match="纯色"):
        run(
            a,
            "template",
            {"view": "相关热图", "x": 0, "y": 0, "width": 30, "height": 10},
        )
    with pytest.raises(ValueError, match="背景"):
        run(a + 255, "distance_map", {"level": 80, "metric": "L1"})


def test_api_empty():
    r = client.post(
        "/api/render", json={"token": "sample", "recipe": {"version": 1, "steps": []}}
    )
    assert r.json()["image"] == client.get("/api/init").json()["sample"]
