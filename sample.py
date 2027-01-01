"""用基本图元绘制海岬灯塔。"""

import cv2 as cv
import numpy as np


def lighthouse():
    a = np.empty((800, 1000, 3), np.uint8)

    def c(code):
        return tuple(bytes.fromhex(code)[::-1])

    def poly(color, *points):
        cv.fillPoly(a, [np.int32(points)], c(color), cv.LINE_AA)

    def line(color, width, *points):
        cv.polylines(a, [np.int32(points)], False, c(color), width, cv.LINE_AA)

    def dot(color, x, y, r):
        cv.circle(a, (x, y), r, c(color), -1, cv.LINE_AA)

    ink = "14384a"
    cream = "fff3cd"
    red = "f45637"
    a[:490] = np.linspace(c("52bdcb"), c("ffedbc"), 490)[:, None, :]
    dot("ffca5e", 336, 304, 164)
    for x, y, r in [
        (0, 320, 68),
        (89, 353, 40),
        (120, 359, 26),
        (995, 214, 101),
        (890, 242, 64),
        (811, 266, 40),
    ]:
        dot(cream, x, y, r)
    a[370:399, :180] = c(cream)
    a[289:317, 740:] = c(cream)
    poly("418b94", (0, 382), (138, 445), (213, 428), (347, 489), (0, 520))
    poly("327686", (1000, 376), (922, 407), (880, 402), (722, 486), (1000, 503))
    a[487:] = np.linspace(c("13a6a9"), c("09556c"), 313)[:, None, :]
    rng = np.random.default_rng(11)
    for i in range(140):
        x, y = int(rng.integers(1000)), int(rng.integers(490, 800))
        line(
            "ffe090" if abs(x - 300) < 100 else "73d2c5",
            int(rng.integers(1, 6)),
            (x, y),
            (x + int(rng.integers(14, 95)), y),
        )
    for x, y, s in [
        (184, 201, 21),
        (228, 166, 15),
        (234, 228, 11),
        (510, 308, 17),
        (562, 289, 10),
    ]:
        line(
            ink,
            4,
            (x - s, y - 5),
            (x - 6, y - 3),
            (x, y + 4),
            (x + 6, y - 3),
            (x + s, y - 6),
        )
    poly(ink, (164, 565), (249, 565), (234, 582), (182, 582))
    poly(cream, (202, 475), (202, 557), (162, 557))
    poly(red, (208, 484), (244, 557), (208, 557))
    poly(
        ink,
        (370, 750),
        (452, 604),
        (572, 558),
        (635, 514),
        (1000, 527),
        (1000, 800),
        (388, 800),
    )
    poly("21606a", (420, 674), (471, 606), (628, 535), (543, 659), (490, 639))
    poly("85aa62", (466, 609), (630, 493), (1000, 468), (1000, 615), (765, 561))
    poly(cream, (763, 445), (831, 396), (903, 447), (903, 510), (763, 510))
    poly(red, (737, 451), (823, 381), (926, 451))
    for x in (802, 860):
        poly(ink, (x, 467), (x + 19, 467), (x + 19, 507), (x, 507))
    poly(cream, (642, 219), (731, 219), (777, 533), (602, 533))
    for y in (269, 404):
        t = (y - 219) // 7
        poly(red, (642 - t, y), (731 + t, y), (742 + t, y + 67), (633 - t, y + 67))
    a[220:533, 700:777] = (a[220:533, 700:777] * 0.84).astype(np.uint8)
    for y in (246, 321, 389, 455):
        line(ink, 12, (672, y - 14), (672, y + 5))
    line(ink, 32, (667, 495), (667, 527))
    line(ink, 6, (687, 68), (687, 135))
    dot(red, 687, 72, 8)
    poly("ffb342", (644, 145), (730, 145), (730, 208), (644, 208))
    dot(cream, 681, 175, 21)
    for x in (644, 664, 708, 730):
        line(ink, 7, (x, 143), (x, 205))
    poly(ink, (619, 145), (687, 92), (752, 145))
    poly(red, (619, 145), (687, 92), (670, 145))
    for y in (188, 211):
        line(ink, 6, (607, y), (764, y))
    for x in range(607, 765, 13):
        line(ink, 3, (x, 188), (x, 211))
    poly(ink, (605, 211), (764, 211), (741, 229), (627, 229))
    poly(
        "d8be71", (524, 599), (661, 533), (693, 533), (618, 571), (827, 632), (838, 661)
    )
    for i in range(35):
        x = int(rng.integers(1000))
        y = int(786 - 0.24 * abs(x - 330) + rng.integers(-18, 58))
        dot(["133645", "205557", "277568"][i % 3], x, y, int(rng.integers(27, 88)))
    for i in range(110):
        x = int(rng.integers(1000))
        y = int(833 - 0.25 * abs(x - 330) + rng.integers(-102, 58))
        line("639877", 3, (x, y), (x - 12, y + 55))
        dot([red, "ffb82c", cream][i % 3], x, y, int(rng.integers(3, 12)))
    return a


def shapes():
    """孔洞、相接的圆、斜置零件，以及几个微小干扰物。"""
    a = np.full((540, 800, 3), (40, 31, 22), np.uint8)
    bg = (40, 31, 22)

    def disk(x, y, r, c):
        cv.circle(a, (x, y), r, c, -1, cv.LINE_AA)

    disk(146, 143, 100, (68, 198, 245))
    disk(146, 143, 46, bg)
    box = np.int32(cv.boxPoints(((400, 145), (190, 122), -24)))
    cv.fillConvexPoly(a, box, (218, 180, 49), cv.LINE_AA)
    for x, y in [(350, 168), (451, 122)]:
        disk(x, y, 22, bg)
    points = np.int32([[571, 206], [655, 37], [746, 206]])
    cv.fillConvexPoly(a, points, (89, 173, 251), cv.LINE_AA)
    for x in [137, 291]:
        disk(x, 394, 87, (149, 225, 107))
    cv.ellipse(a, (512, 398), (72, 112), 53, 0, 360, (211, 150, 237), -1, cv.LINE_AA)
    disk(512, 398, 24, bg)
    for j in range(5):
        for i in range(3):
            disk(663 + i * 47, 315 + j * 40, 4 + j * 2, (240, 237, 209))
    return a


def uneven_light():
    """低对比度灰阶纸面，叠加平滑照明、细噪声和盐粒。"""
    paper = np.full((540, 800), 226, np.uint8)
    cv.rectangle(paper, (45, 39), (755, 495), 166, 3)
    cv.putText(
        paper,
        "ARCHIVE   /   072",
        (84, 136),
        cv.FONT_HERSHEY_DUPLEX,
        1.8,
        128,
        3,
        cv.LINE_AA,
    )
    for j, txt in enumerate(
        ["MODEL    E-04", "RADIUS   17.25 mm", "OPTICS   /   08", "BATCH    003182"]
    ):
        cv.putText(
            paper,
            txt,
            (86, 233 + j * 63),
            cv.FONT_HERSHEY_SIMPLEX,
            1.03,
            144,
            2,
            cv.LINE_AA,
        )
    rng = np.random.default_rng(378)
    for i in range(42):
        x = 527 + i * 4
        cv.line(
            paper,
            (x, 204),
            (x, 418),
            int(rng.choice([98, 130, 209, 226])),
            int(rng.integers(1, 4)),
        )
    y, x = np.indices(paper.shape, dtype=np.float32)
    light = 0.43 + 0.53 * (x / 800) + 0.07 * np.sin(y / 85)
    img = np.clip(paper * light + rng.normal(0, 6, paper.shape), 0, 255).astype(
        np.uint8
    )
    img[rng.random(paper.shape) < 0.004] = 255
    return img


def fabrics():
    a = np.full((540, 800, 3), (38, 32, 23), np.uint8)
    y, x = np.indices((222, 222), dtype=np.float32)
    for i, (angle, period) in enumerate(
        [(0, 10), (45, 10), (90, 10), (-30, 6), (0, 20), (60, 16)]
    ):
        rad = np.deg2rad(angle)
        wave = 0.5 + 0.5 * np.cos(
            2 * np.pi * (np.cos(rad) * x + np.sin(rad) * y) / period
        )
        if i > 2:
            wave = 0.65 * wave + 0.35 * (0.5 + 0.5 * np.cos(2 * np.pi * y / 7))
        texture = (np.array([61, 90, 171]) + wave[:, :, None] * [140, 117, 64]).astype(
            np.uint8
        )
        tx, ty = 39 + 250 * (i % 3), 32 + 253 * (i // 3)
        a[ty : ty + 222, tx : tx + 222] = texture
    return a


def card():
    """已知四个角的色卡，用于透视展开。"""
    ref = np.full((540, 800, 3), (237, 244, 249), np.uint8)
    cv.putText(
        ref,
        "LAB  /  COLOR  24",
        (47, 74),
        cv.FONT_HERSHEY_DUPLEX,
        1.55,
        (48, 49, 21),
        3,
        cv.LINE_AA,
    )
    for j in range(4):
        for i in range(6):
            color = cv.cvtColor(
                np.uint8([[[i * 30 + j * 4, 225 - j * 43, 238 - j * 22]]]),
                cv.COLOR_HSV2BGR,
            )[0, 0]
            x, y = 43 + i * 122, 109 + j * 99
            cv.rectangle(
                ref, (x, y), (x + 99, y + 78), tuple(int(c) for c in color), -1
            )
    for i in range(4):
        cv.circle(
            ref, [(17, 17), (782, 17), (782, 522), (17, 522)][i], 8, (33, 33, 33), -1
        )
    src = np.float32([[0, 0], [799, 0], [799, 539], [0, 539]])
    pts = np.float32([[144, 43], [703, 86], [767, 485], [40, 512]])
    return cv.warpPerspective(
        ref, cv.getPerspectiveTransform(src, pts), (800, 540), borderValue=(68, 56, 38)
    )


def atlas():
    """虚构海岛航图。标线、灯标、测深数字及细节用于配准。"""
    a = np.full((520, 760, 3), (219, 226, 203), np.uint8)
    rng = np.random.default_rng(730)
    ink = (67, 57, 22)
    coral = (39, 75, 210)
    for x in range(35, 760, 64):
        cv.line(a, (x, 0), (x, 520), (189, 201, 166), 1)
    for y in range(25, 520, 64):
        cv.line(a, (0, y), (760, y), (189, 201, 166), 1)
    for x, y, r in [
        (138, 194, 94),
        (257, 344, 59),
        (529, 224, 109),
        (595, 376, 42),
        (405, 105, 53),
        (109, 413, 23),
    ]:
        angles = np.linspace(0, np.pi * 2, 40, endpoint=False)
        shape = (
            np.column_stack([np.cos(angles), np.sin(angles) * 0.74])
            * rng.uniform(0.69, 1.18, (40, 1))
            * r
        )
        for scale, color in [
            (1.25, (175, 213, 167)),
            (1.09, (138, 174, 118)),
            (1, (181, 229, 247)),
            (0.7, (106, 161, 129)),
        ]:
            contour = np.int32(shape * scale + [x, y])
            cv.fillPoly(a, [contour], color, cv.LINE_AA)
            if scale == 1:
                cv.polylines(a, [contour], True, ink, 2, cv.LINE_AA)
    for _ in range(130):
        x, y = rng.integers([23, 78], [708, 475]).tolist()
        cv.putText(
            a,
            str(rng.integers(2, 97)),
            (x, y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.34,
            ink,
            1,
            cv.LINE_AA,
        )
    route = [
        (56, 292),
        (174, 254),
        (311, 278),
        (390, 393),
        (499, 334),
        (666, 283),
        (694, 146),
    ]
    cv.polylines(a, [np.int32(route)], False, coral, 3, cv.LINE_AA)
    for i, pt in enumerate(route, 1):
        cv.circle(a, pt, 11, ink, -1, cv.LINE_AA)
        cv.putText(
            a, str(i), (pt[0] - 5, pt[1] + 5), 0, 0.44, (255, 255, 255), 1, cv.LINE_AA
        )
    cv.rectangle(a, (0, 0), (759, 57), ink, -1)
    cv.putText(
        a,
        "PELAGOS   /   ISLAND PASSAGE",
        (25, 39),
        0,
        0.88,
        (212, 243, 255),
        2,
        cv.LINE_AA,
    )
    cv.putText(a, "07   N  23  41", (560, 36), 0, 0.62, (101, 182, 255), 2, cv.LINE_AA)
    cv.putText(
        a,
        "1 : 25 000     +---+---+---+---+      2 NM",
        (39, 499),
        0,
        0.47,
        ink,
        1,
        cv.LINE_AA,
    )
    cv.rectangle(a, (9, 9), (750, 510), ink, 2)
    return a


def chart_matrix():
    return cv.getPerspectiveTransform(
        np.float32([[0, 0], [759, 0], [759, 519], [0, 519]]),
        np.float32([[57, 61], [731, 14], [699, 492], [29, 448]]),
    )


def oblique():
    view = cv.warpPerspective(
        atlas(), chart_matrix(), (760, 520), borderValue=(62, 44, 21)
    )
    return cv.convertScaleAbs(view, alpha=0.88, beta=12)


def shell_scene(damaged=False):
    """构造带圆角、镜头开孔、反光和局部遮挡的背壳静物。"""
    y, x = np.indices((520, 680))
    rng = np.random.default_rng(15)
    grain = rng.normal(0, 2.4, x.shape) + np.sin(0.07 * (x + 3 * y)) * 1.3
    base = np.uint8(
        np.clip(
            np.array([153, 182, 203]) + (0.038 * x - 0.034 * y + grain)[..., None],
            0,
            255,
        )
    )

    def rounded(x0, y0, x1, y1, r):
        m = np.zeros(x.shape, np.uint8)
        cv.rectangle(m, (x0 + r, y0), (x1 - r, y1), 255, -1)
        cv.rectangle(m, (x0, y0 + r), (x1, y1 - r), 255, -1)
        for u in (x0 + r, x1 - r):
            for v in (y0 + r, y1 - r):
                cv.circle(m, (u, v), r, 255, -1)
        return m

    mask = rounded(217, 40, 467, 479, 42)
    mask[rounded(235, 61, 324, 146, 22) > 0] = 0
    cv.circle(mask, (403, 380), 13, 0, -1)
    shadow = cv.GaussianBlur(np.roll(mask, (10, 13), axis=(0, 1)), (47, 47), 0)
    canvas = np.uint8(base * (1 - 0.34 * shadow[:, :, None] / 255))
    light = (
        86 * np.exp(-(((x + 0.36 * y - 433) / 19) ** 2))
        + 12 * np.cos(0.02 * x)
        - 0.038 * y
        + grain * 0.25
    )
    coat = np.uint8(np.clip(np.array([146, 137, 32]) + light[:, :, None], 0, 255))
    canvas[mask > 0] = coat[mask > 0]
    contours = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    cv.drawContours(canvas, contours, -1, (93, 82, 12), 3, cv.LINE_AA)
    cv.putText(
        canvas,
        "SETO / 03",
        (278, 433),
        cv.FONT_HERSHEY_DUPLEX,
        0.68,
        (105, 96, 19),
        1,
        cv.LINE_AA,
    )
    cv.circle(canvas, (341, 261), 64, (125, 116, 22), 3, cv.LINE_AA)
    cv.circle(canvas, (341, 261), 58, (173, 158, 53), 2, cv.LINE_AA)
    if damaged:
        for width, color in ((4, (61, 71, 27)), (2, (213, 241, 241))):
            cv.polylines(
                canvas,
                [np.int32([[269, 176], [324, 283], [318, 299], [374, 374]])],
                False,
                color,
                width,
                cv.LINE_AA,
            )
    else:
        cv.line(canvas, (437, 380), (680, 272), (84, 70, 52), 34, cv.LINE_AA)
        cv.line(canvas, (437, 376), (680, 268), (201, 210, 234), 26, cv.LINE_AA)
        cv.line(canvas, (437, 376), (491, 352), (75, 93, 227), 26, cv.LINE_AA)
    return canvas


def flange_mask():
    """绘制支架时使用的理想几何标注，保留全部六个真实孔。"""
    m = np.zeros((500, 720), np.uint8)
    cv.fillPoly(
        m,
        [
            np.int32(
                [
                    (125, 140),
                    (271, 140),
                    (313, 74),
                    (562, 74),
                    (612, 150),
                    (612, 369),
                    (506, 432),
                    (170, 432),
                    (101, 325),
                ]
            )
        ],
        255,
    )
    for u, v, r in [
        (325, 273, 97),
        (528, 176, 38),
        (507, 336, 28),
        (159, 226, 16),
        (220, 372, 17),
        (366, 129, 12),
    ]:
        cv.circle(m, (u, v), r, 0, -1)
    return m


def flange():
    """黄铜支架及螺孔。"""
    y, x = np.indices((500, 720))
    grain = np.random.default_rng(91).normal(0, 3, x.shape)
    canvas = np.uint8(np.array([62, 49, 33]) + (grain + x * 0.024)[:, :, None])
    m = flange_mask()
    light = 25 * np.cos(0.029 * x + 0.01 * y) + grain + 20 * np.sin(y * 1.37)
    metal = np.uint8(np.clip(np.array([72, 166, 210]) + light[..., None], 0, 255))
    canvas[m > 0] = metal[m > 0]
    contours = cv.findContours(m, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    cv.drawContours(canvas, contours, -1, (134, 207, 252), 4, cv.LINE_AA)
    cv.putText(
        canvas,
        "T-64",
        (391, 190),
        cv.FONT_HERSHEY_DUPLEX,
        0.63,
        (36, 75, 113),
        1,
        cv.LINE_AA,
    )
    return canvas


def stripe_chart():
    """横向正好 24 周的干扰，叠在无裁切余量问题的原创灰阶测试图上。"""
    h, w = 224, 320
    a = np.full((h, w), 113, np.uint8)
    cv.rectangle(a, (24, 27), (295, 190), 160, -1)
    cv.circle(a, (90, 118), 39, 81, -1, cv.LINE_AA)
    cv.circle(a, (90, 118), 17, 145, -1, cv.LINE_AA)
    cv.putText(a, "F / 24", (149, 114), cv.FONT_HERSHEY_DUPLEX, 1.05, 91, 2, cv.LINE_AA)
    cv.line(a, (153, 138), (260, 151), 201, 4, cv.LINE_AA)
    wave = np.rint(36 * np.cos(2 * np.pi * 24 * np.arange(w) / w)).astype(np.int16)
    return (a.astype(np.int16) + wave).astype(np.uint8)


def clean_chart(image):
    """Clean geometry behind the five-tap example; shared crop so truth stays registered."""
    return image[36:292, 32:352].copy()


def blurred_chart():
    """Independent circular horizontal 5-tap average of the geometric test chart."""
    a = clean_chart(shapes()).astype(np.float32)
    return np.rint(sum(np.roll(a, j, axis=1) for j in range(-2, 3)) / 5).astype(
        np.uint8
    )


def lens_grid_clean():
    """Synthetic straight calibration-like grid, not a measured camera target."""
    h, w = 480, 640
    a = np.full((h, w, 3), 24, np.uint8)
    for x in range(20, w, 40):
        cv.line(a, (x, 0), (x, h - 1), (200, 220, 240), 2, cv.LINE_AA)
    for y in range(20, h, 40):
        cv.line(a, (0, y), (w - 1, y), (200, 220, 240), 2, cv.LINE_AA)
    cv.circle(a, (w // 2, h // 2), 36, (60, 180, 255), 3, cv.LINE_AA)
    return a


def lens_grid():
    """Distort a clean synthetic grid with the demo's known camera model."""
    a = lens_grid_clean()
    h, w = a.shape[:2]
    f = 0.8 * max(w, h)
    k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]], np.float64)
    d = np.array([-0.2, 0.05, 0.01, -0.01, 0], np.float64)
    yy, xx = np.mgrid[:h, :w]
    distorted_xy = np.float32(np.stack([xx, yy], axis=-1)).reshape(-1, 1, 2)
    undistorted_xy = cv.undistortPoints(distorted_xy, k, d, P=k).reshape(h, w, 2)
    return cv.remap(
        a, undistorted_xy, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT
    )


def chessboard():
    """Synthetic 10×7 square board, nine by six inner corners."""
    square, margin = 48, 36
    cols, rows = 10, 7
    a = np.full(
        (rows * square + 2 * margin, cols * square + 2 * margin, 3), 255, np.uint8
    )
    for y in range(rows):
        for x in range(cols):
            if (x + y) % 2 == 0:
                a[
                    margin + y * square : margin + (y + 1) * square,
                    margin + x * square : margin + (x + 1) * square,
                ] = 24
    return a


def reconstruction_chart():
    """Large shapes, narrow attached spurs and small isolated bright/dark dots."""
    a = np.full((240, 320), 105, np.uint8)
    cv.rectangle(a, (30, 30), (128, 105), 220, -1)
    cv.line(a, (128, 65), (185, 65), 220, 2)
    cv.circle(a, (245, 65), 3, 220, -1)
    cv.rectangle(a, (30, 150), (128, 212), 25, -1)
    cv.line(a, (128, 183), (185, 183), 25, 2)
    cv.circle(a, (245, 183), 3, 25, -1)
    return a


DEMOS = {
    "reconstruction_chart": ("亮暗区域与细连接", reconstruction_chart),
    "chessboard": ("合成棋盘格 · 9×6 内角点", chessboard),
    "lens_grid": ("合成镜头畸变网格", lens_grid),
    "blurred_chart": ("水平五点运动模糊标板", blurred_chart),
    "shell": ("背壳与遮挡", shell_scene),
    "damage": ("背壳划痕", lambda: shell_scene(True)),
    "flange": ("多孔支架", flange),
    "oblique": ("斜拍航图", oblique),
    "atlas": ("航图原版", atlas),
    "sample": ("海岬灯塔", lighthouse),
    "shapes": ("几何零件", shapes),
    "paper": ("阴影票据", uneven_light),
    "fabrics": ("方向织纹", fabrics),
    "card": ("斜拍色卡", card),
    "stripe_chart": ("周期条纹标板", stripe_chart),
}
