"""Bounded local ranking contact sheet; scores come exclusively from the ranking."""

import cv2
import numpy as np

from runtime import bgr, png

MAX_SHEET_TOP_K = 24
DEFAULT_SHEET_TOP_K = 12
THUMB_W, THUMB_H = 200, 132
COLS = 4
CELL_W, CELL_H = 224, 190
HEADER_H = 184
BG = (40, 36, 32)
CARD = (56, 51, 46)
INK = (245, 245, 245)
MUTED = (197, 196, 193)


def thumbnail(a):
    """Aspect-preserving display copy. Never modify or rescale a comparison input."""
    h, w = a.shape[:2]
    scale = min(THUMB_W / w, THUMB_H / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(
        a, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
    )
    canvas = np.full((THUMB_H, THUMB_W, 3), BG, np.uint8)
    x, y = (THUMB_W - nw) // 2, (THUMB_H - nh) // 2
    canvas[y : y + nh, x : x + nw] = bgr(resized)
    return canvas


def label(a, s, x, y, *, size=0.48, color=INK):
    cv2.putText(a, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def filename_label(name):
    # Portable built-in font has no CJK or arbitrary Unicode glyphs. The JSON
    # always identifies the exact candidate by rank, including non-ASCII names.
    if not name.isascii() or not name.isprintable():
        return "Filename: see JSON"
    return name if len(name) <= 23 else name[:20] + "..."


class ContactSheet:
    def __init__(self, top_k):
        if type(top_k) is not int or not 1 <= top_k <= MAX_SHEET_TOP_K:
            raise ValueError("缩略排名图的 Top-K 须为 1–24")
        self.top_k = top_k
        self.query = None
        self.entries = {}

    def set_query(self, image):
        self.query = thumbnail(image)

    def offer(self, name, key, image):
        # Only keep the best K small display copies, using exactly the same sort
        # key the final JSON uses. No candidate paths are opened here.
        if len(self.entries) >= self.top_k:
            worst = max(self.entries, key=lambda n: self.entries[n][0])
            if key >= self.entries[worst][0]:
                return
            del self.entries[worst]
        self.entries[name] = (key, thumbnail(image))

    def render(self, result):
        rows = [r for r in result["results"] if r["status"] == "ranked"][: self.top_k]
        if self.query is None or set(self.entries) != {r["reference"] for r in rows}:
            raise RuntimeError("缩略图与排名结果不一致")
        grid_rows = max(1, (len(rows) + COLS - 1) // COLS)
        a = np.full((HEADER_H + grid_rows * CELL_H, COLS * CELL_W, 3), BG, np.uint8)
        a[29 : 29 + THUMB_H, 12 : 12 + THUMB_W] = self.query
        label(a, "QUERY", 12, 20)
        label(a, filename_label(result["query"]), 12, 177, size=0.40, color=MUTED)
        x = CELL_W + 6
        label(a, "Reference ranking", x, 31, size=0.75)
        label(a, result["recipe"]["steps"][0]["op"], x, 55)
        label(a, f"Metric: {result['metric']} ({result['order']})", x, 81, size=0.57)
        n = result["counts"]["ranked"]
        total = len(result["results"])
        label(a, f"Showing {len(rows)} of {n} ranked / {total} candidates", x, 108)
        label(a, f"Unranked: {total - n} (see JSON for status)", x, 131, color=MUTED)
        label(
            a,
            "Display only; scores rounded. JSON contains exact ranks and names.",
            x,
            155,
            size=0.40,
            color=MUTED,
        )
        if not rows:
            label(
                a,
                "No ranked candidates. See JSON for all results.",
                12,
                HEADER_H + 40,
                size=0.65,
            )
        for i, row in enumerate(rows):
            gx, gy = (i % COLS) * CELL_W, HEADER_H + (i // COLS) * CELL_H
            a[gy + 3 : gy + CELL_H - 3, gx + 3 : gx + CELL_W - 3] = CARD
            a[gy + 28 : gy + 28 + THUMB_H, gx + 12 : gx + 12 + THUMB_W] = self.entries[
                row["reference"]
            ][1]
            label(a, f"#{row['rank']}  {row['score']:.8g}", gx + 12, gy + 20)
            label(
                a,
                filename_label(row["reference"]),
                gx + 12,
                gy + 178,
                size=0.40,
                color=MUTED,
            )
        return png(a)
