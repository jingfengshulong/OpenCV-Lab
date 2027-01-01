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


def tiff_layout(im):
    """Accept only layouts that preserve the original integer gray/RGB samples."""
    tags = im.tag_v2
    if tags.next or 330 in tags:  # Also reject cycles and reduced-resolution SubIFDs.
        raise ValueError("TIFF 仅接受单页图，不支持多页或金字塔")
    if tags.get(274, 1) != 1:
        raise ValueError("TIFF 仅接受标准方向（Orientation=1）")
    samples = tags.get(277, 1)
    if (samples, tags.get(262)) not in ((1, 1), (3, 2)) or 338 in tags:
        raise ValueError("TIFF 仅接受黑为零灰度或 RGB，不支持反相灰度、额外通道等")
    bits = tags.get(258, (1,))
    if bits not in ((8,) * samples, (16,) * samples):
        raise ValueError("TIFF 仅接受每通道 8/16 位无符号整数")
    if tags.get(339, (1,) * samples) != (1,) * samples:
        raise ValueError("TIFF 仅接受每通道 8/16 位无符号整数")
    if tags.get(284, 1) != 1 or any(t in tags for t in (322, 323, 324, 325)):
        raise ValueError("TIFF 仅接受交错条带存储，不支持分平面或瓦片")
    if tags.get(259, 1) not in (1, 5, 8, 32946, 32773):
        raise ValueError("TIFF 仅接受未压缩、LZW、Deflate 或 PackBits")
    return np.uint8 if bits[0] == 8 else np.uint16, samples


def decode(data):
    if not 0 < len(data) <= MAX_BYTES:
        raise ValueError("文件须非空且不超过 12 MiB")
    try:
        tiff_expected = None
        with Image.open(
            io.BytesIO(data), formats=["PNG", "JPEG", "BMP", "WEBP", "TIFF"]
        ) as im:
            encoded_format = im.format
            w, h = im.size
            bounds(w, h)
            if im.format == "TIFF":
                tiff_expected = tiff_layout(im)
            if getattr(im, "is_animated", False):
                raise ValueError("仅接受静态图")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取，请使用 PNG、JPEG、BMP、WebP 或单页 TIFF") from exc
    try:
        a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError("图像解码失败") from exc
    if a is None or a.shape[:2] != (h, w):
        raise ValueError("图像解码失败或尺寸不符")
    if tiff_expected is not None:
        dtype, channels = tiff_expected
        if a.dtype != dtype or a.shape != (
            (h, w) if channels == 1 else (h, w, channels)
        ):
            raise ValueError("TIFF 解码的位深或通道数与文件标记不符")
    if a.dtype not in (np.uint8, np.uint16):
        raise ValueError("仅接受 8/16 位无符号图")
    channels = 1 if a.ndim == 2 else a.shape[2]
    # Describe decoder output, not inferred file bit depth (e.g. indexed PNG).
    # Reductions do not allocate another image. Alpha is counted before discarding it.
    note = (
        f"{a.dtype} · {channels} 通道 · {encoded_format}"
        f" · 解码值 {int(a.min())}–{int(a.max())}"
        + ("（含 alpha）" if channels == 4 else "")
    )
    if a.dtype == np.uint16:
        a = np.rint(a / np.float32(257)).astype(np.uint8)
        note += " · 16 位按 1/257 缩放取最近整数（不拉伸值域）"
    else:
        note += " · 8 位不缩放"
    if channels == 4:
        a = cv2.cvtColor(a, cv2.COLOR_BGRA2BGR)
        note += " · 已丢弃透明度（不与背景混合）"
    note += f" · 处理值 {int(a.min())}–{int(a.max())}"
    note += (
        " · TIFF 标准方向" if encoded_format == "TIFF" else " · 不应用 EXIF 自动旋转"
    )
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
