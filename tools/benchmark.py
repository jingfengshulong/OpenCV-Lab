"""自动启动独立服务，测量本机串行请求的耗时和 RSS。请先停止已有服务。"""

import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import httpx
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]


def run(client, proc):
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError("服务启动失败")
        try:
            if client.get("/").is_success:
                break
        except httpx.ConnectError:
            pass
        time.sleep(0.1)
    memory = psutil.Process(proc.pid)

    def rss():
        return memory.memory_info().rss / 1024**2

    baseline = rss()

    def render(i, token="sample"):
        body = {
            "token": token,
            "recipe": {
                "version": 1,
                "steps": [
                    {
                        "op": "canny",
                        "enabled": True,
                        "params": {"low": 40 + i % 70, "high": 180 + i, "norm": "L2"},
                    }
                ],
            },
        }
        start = time.perf_counter()
        r = client.post("/api/render", json=body)
        r.raise_for_status()
        return 1000 * (time.perf_counter() - start)

    for i in range(10):
        render(i)
    warm = rss()
    times = []
    mem = []
    for i in range(100):
        times.append(render(i))
        mem.append(rss())
    print(
        f"100 次样图 Canny，HTTP 中位 {statistics.median(times):.1f} ms，P95 {sorted(times)[94]:.1f} ms"
    )
    print(
        f"服务 RSS，启动 {baseline:.1f} MiB，预热后 {warm:.1f}，逐次采样最大 {max(mem):.1f}，末次 {mem[-1]:.1f}"
    )

    def upload(h, w):
        a = np.zeros((h, w, 3), np.uint8)
        a[::5, ::2, 1] = 211
        return client.post("/api/upload", content=cv2.imencode(".png", a)[1].tobytes())

    assert upload(1024, 4097).status_code == 400
    assert upload(2049, 2048).status_code == 400
    ids = []
    for _ in range(5):
        ids.append(upload(2048, 2048).raise_for_status().json()["token"])
    ms = render(1, ids[-1])
    try:
        render(2, ids[0])
        raise AssertionError("最早上传应已淘汰")
    except httpx.HTTPStatusError as exc:
        assert exc.response.status_code == 404
    print(
        f"连续上传 5 张 2048×2048 后，末张 Canny {ms:.1f} ms，RSS {rss():.1f} MiB，首张已淘汰，超限均拒绝"
    )


if __name__ == "__main__":
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8765)) == 0:
            raise RuntimeError("请先停止 8765 端口的服务")
    proc = subprocess.Popen(
        [sys.executable, "app.py"], cwd=ROOT, stdout=subprocess.DEVNULL
    )
    try:
        with httpx.Client(
            base_url="http://127.0.0.1:8765",
            headers={"X-Lab": "1"},
            timeout=30,
            trust_env=False,
        ) as client:
            run(client, proc)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
