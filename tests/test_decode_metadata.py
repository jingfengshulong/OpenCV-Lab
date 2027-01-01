"""Import notes describe actual decoded content, not extension or acquired metadata."""

import base64
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from runtime import decode

client = TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lab": "1"})


@pytest.mark.parametrize("endpoint", ["upload", "template"])
def test_low_range_tiff(endpoint):
    raw = np.uint16([[514, 771, 1028, 1285, 1542]])
    data = cv2.imencode(".tif", raw)[1].tobytes()
    response = client.post(
        "/api/" + endpoint, content=data, headers={"Content-Type": "image/jpeg"}
    )
    assert response.status_code == 200
    asset = response.json()
    assert "uint16 · 1 通道 · TIFF · 解码值 514–1542" in asset["note"]
    assert "1/257" in asset["note"] and "不拉伸值域" in asset["note"]
    assert "处理值 2–6" in asset["note"] and "TIFF 标准方向" in asset["note"]
    assert (
        asset["image"]["width"],
        asset["image"]["height"],
        asset["image"]["type"],
    ) == (5, 1, "灰度")
    data = base64.b64decode(asset["image"]["url"].split(",")[1])
    actual = cv2.imdecode(np.frombuffer(data, np.uint8), -1)
    np.testing.assert_array_equal(actual, np.uint8([[2, 3, 4, 5, 6]]))


def test_alpha_raw_range_is_not_processed_range():
    a = np.uint16([[[514, 771, 1028, 0], [1285, 1542, 1799, 65535]]])
    b, note = decode(cv2.imencode(".png", a)[1].tobytes())
    np.testing.assert_array_equal(b, np.uint8([[[2, 3, 4], [5, 6, 7]]]))
    assert "uint16 · 4 通道 · PNG · 解码值 0–65535（含 alpha）" in note
    assert "已丢弃透明度（不与背景混合）" in note
    assert "处理值 2–7" in note


def test_non_tiff_exif_orientation_is_ignored_and_not_disclosed():
    a = np.arange(25 * 43, dtype=np.uint8).reshape(25, 43)
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "PRIVATE-TAG-DO-NOT-DISCLOSE"
    raw = io.BytesIO()
    Image.fromarray(a).save(raw, format="JPEG", exif=exif, quality=97)
    result, note = decode(raw.getvalue())
    expected = cv2.imdecode(
        np.frombuffer(raw.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED
    )
    np.testing.assert_array_equal(result, expected)
    assert result.shape == a.shape
    assert "uint8 · 1 通道 · JPEG" in note
    assert f"解码值 {expected.min()}–{expected.max()}" in note
    assert "8 位不缩放" in note and "不应用 EXIF 自动旋转" in note
    assert "PRIVATE-TAG" not in note
