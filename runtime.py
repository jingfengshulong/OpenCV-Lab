"""界面与导出脚本共用的输入约定。"""

import io

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(2)
cv2.ocl.setUseOpenCL(False)
MAX_BYTES = 12 * 1024**2
MAX_PIXELS = 4_194_304


def bounds(w, h):
    if min(w, h) < 1 or max(w, h) > 4096 or w * h > MAX_PIXELS:
        raise ValueError("宽高须为 1–4096，最多 4,194,304 像素")


def decode(data):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("文件须非空且不超过 12 MiB")
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "BMP", "WEBP"]) as im:
            w, h = im.size
            bounds(w, h)
            if getattr(im, "is_animated", False):
                raise ValueError("仅接受静态图")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取，请使用 PNG、JPEG、BMP 或 WebP") from exc
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None or a.shape[:2] != (h, w):
        raise ValueError("图像解码失败或尺寸不符")
    note = f"{a.dtype} · {1 if a.ndim == 2 else a.shape[2]} 通道"
    if a.dtype == np.uint16:
        a = np.rint(a / np.float32(257)).astype(np.uint8)
        note += " · 16 位按 1/257 缩放"
    if a.dtype != np.uint8:
        raise ValueError("仅接受 8/16 位无符号图")
    if a.ndim == 3 and a.shape[2] == 4:
        a = cv2.cvtColor(a, cv2.COLOR_BGRA2BGR)
        note += " · 已丢弃透明度"
    return a, note


def gray(a):
    return a if a.ndim == 2 else cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)


def bgr(a):
    return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a.copy()


def png(a):
    ok, buf = cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError("PNG 编码失败")
    return buf.tobytes()


def roi(a, x, y, width, height):
    # 0.0001% 固定精度，避免边界被二进制浮点误差向左取整。
    x, y, width, height = [round(v * 10000) for v in (x, y, width, height)]
    unit = 1_000_000
    if x + width > unit or y + height > unit:
        raise ValueError("起点与范围之和不能超过 100%")
    h, w = a.shape[:2]
    x0, y0 = w * x // unit, h * y // unit
    return (
        x0,
        y0,
        max(x0 + 1, w * (x + width) // unit),
        max(y0 + 1, h * (y + height) // unit),
    )


def stretch(a):
    return cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
