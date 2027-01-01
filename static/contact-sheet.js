"use strict";
// Shared, bounded raster layout. Callers supply already displayed images and public labels only.
window.labContactSheet = function ({ rows, summary, partial, heading, withNotes = false }) {
  const columns = Math.min(4, Math.ceil(Math.sqrt(rows.length)));
  const pad = 12, tileW = 280, tileH = withNotes ? 249 : 224, header = 76, boxW = 256, boxH = 144;
  const canvas = document.createElement("canvas");
  canvas.width = pad + columns * (tileW + pad);
  canvas.height = header + Math.ceil(rows.length / columns) * (tileH + pad);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw Error("浏览器不支持绘图");
  const fill = (color, x, y, w, h) => {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, w, h);
  };
  const label = (s, x, y, size, color, width) => {
    ctx.font = size + 'px system-ui, "Microsoft YaHei", "PingFang SC", sans-serif';
    ctx.fillStyle = color;
    ctx.fillText(s, x, y, width);
  };
  fill("#edf2f3", 0, 0, canvas.width, canvas.height);
  label(heading, pad, 31, 23, "#132b36", canvas.width - 2 * pad);
  label(summary, pad, 58, 16, partial ? "#993817" : "#415b65", canvas.width - 2 * pad);
  rows.forEach(({ title, meta, state, img, w, h, note }, i) => {
    const x = pad + i % columns * (tileW + pad);
    const y = header + Math.floor(i / columns) * (tileH + pad);
    const bx = x + pad, by = y + 39;
    fill("#ffffff", x, y, tileW, tileH);
    label(title, bx, y + 26, 19, "#132b36", boxW);
    fill("#eef2f3", bx, by, boxW, boxH);
    if (img) {
      // The thumbnail may have been rounded while shrinking, so use the
      // original dimensions retained by the API for the report aspect ratio.
      const scale = Math.min(boxW / w, boxH / h);
      const dw = Math.max(1, Math.round(w * scale)), dh = Math.max(1, Math.round(h * scale));
      const left = bx + Math.floor((boxW - dw) / 2), top = by + Math.floor((boxH - dh) / 2);
      fill("#ffffff", left, top, dw, dh);
      for (let j = 0; j < dh; j += 8)
        for (let k = (Math.floor(j / 8) % 2) * 8; k < dw; k += 16)
          fill("#cbd4d7", left + k, top + j, Math.min(8, dw - k), Math.min(8, dh - j));
      ctx.drawImage(img, left, top, dw, dh);
    } else {
      label(state, bx + pad, by + boxH / 2 + 6, 20, "#884226", boxW - 2 * pad);
    }
    label([state, meta].filter(Boolean).join(" · "), bx, y + 209, 15, "#374d57", boxW);
    if (withNotes && note) label(note, bx, y + 233, 14, "#374d57", boxW);
  });
  return canvas;
};
