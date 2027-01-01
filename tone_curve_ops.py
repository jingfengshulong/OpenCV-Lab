"""Five-point 8-bit tone mapping; the reported table is the table actually applied."""

import cv2
import numpy as np

from runtime import bounds
from standard_ops import COLOR, SAME, choice, num, op


@op(
    COLOR,
    "五点色调曲线",
    "LUT",
    "core__array",
    "固定五个输入灰阶，拖动输出值形成折线。默认恒等；可反相、压平或建立 S 形对比度，不要求递增。",
    SAME,
    choice(
        "mode",
        "应用通道",
        "各通道",
        ["各通道", "仅亮度 Y"],
        "各颜色通道共用一张表；仅亮度模式改 YCrCb 的 Y，转回 BGR 有量化和色域截断。灰度图直接查表。",
    ),
    *(
        num(
            f"y{x}",
            f"输入 {x} → 输出",
            x,
            0,
            255,
            "相邻控制点间线性插值；非负半整数向上取整。",
        )
        for x in (0, 64, 128, 192, 255)
    ),
)
def tone_curve(a, mode, y0, y64, y128, y192, y255):
    bounds(a.shape[1], a.shape[0])
    xs = (0, 64, 128, 192, 255)
    ys = (y0, y64, y128, y192, y255)
    lut = np.empty(256, np.uint8)
    for x, right, low, high in zip(xs, xs[1:], ys, ys[1:]):
        width = right - x
        t = np.arange(width + 1, dtype=np.int32)
        # Exact integer interpolation of unsigned intensities; nearest, ties up.
        lut[x : right + 1] = (2 * ((width - t) * low + t * high) + width) // (2 * width)
    report = {
        "function": "cv2.LUT",
        "channel_mapping": "gray"
        if a.ndim == 2
        else ("BGR" if mode == "各通道" else "Y"),
        "input_knots": list(xs),
        "output_knots": list(ys),
        "rounding": "nearest, ties up",
        "lut": lut.tolist(),
    }
    if xs == ys:
        # Identity must not introduce an 8-bit YCrCb round-trip.
        return a.copy(), report
    if a.ndim == 2 or mode == "各通道":
        return cv2.LUT(a, lut), report
    ycc = cv2.cvtColor(a, cv2.COLOR_BGR2YCrCb)
    ycc[:, :, 0] = cv2.LUT(ycc[:, :, 0], lut)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), report
