"use strict";
// Whole-image and rectangular measurements on the 8-bit PNG actually shown in the workbench.
// Each result contains just histograms/scalars, not the input or a pixel cache.
const labImageStats = (() => {
  const luminance = (r, g, b) => (r * 9798 + g * 19235 + b * 3735 + 16384) >> 15;
  function summarize(bins, count) {
    let sum = 0, sum2 = 0, seen = 0, p05, p95;
    const lo = Math.ceil(count * 5 / 100), hi = Math.ceil(count * 95 / 100);
    for (let v = 0; v < 256; v++) {
      const n = bins[v];
      sum += n * v;
      sum2 += n * v * v;
      seen += n;
      if (p05 === undefined && seen >= lo) p05 = v;
      if (p95 === undefined && seen >= hi) p95 = v;
    }
    const mean = sum / count;
    return {
      minimum: bins.findIndex((n) => n > 0),
      maximum: bins.findLastIndex((n) => n > 0),
      mean,
      std: Math.sqrt(Math.max(0, sum2 / count - mean * mean)),
      p05, p95, p95_minus_p05: p95 - p05,
      fraction_at_0: bins[0] / count, fraction_at_255: bins[255] / count,
    };
  }

  function histograms() {
    return Object.fromEntries(["gray", "r", "g", "b"].map(k => [k, new Uint32Array(256)]));
  }

  function accumulateRow(bins, rgba, offset, width, grayRow) {
    for (let x = 0, i = offset; x < width; x++, i += 4) {
      // Generated transparency is binary. Fully transparent pixels count as black.
      const visible = rgba[i + 3] !== 0, r = visible ? rgba[i] : 0,
        g = visible ? rgba[i + 1] : 0, b = visible ? rgba[i + 2] : 0;
      const v = luminance(r, g, b);
      if (grayRow) grayRow[x] = v;
      bins.gray[v]++; bins.r[r]++; bins.g[g]++; bins.b[b]++;
    }
  }

  function planesFor(bins, count) {
    return Object.fromEntries(Object.entries(bins).map(([k, v]) => [k, summarize(v, count)]));
  }

  function rectangle(width, height, a, b) {
    if (![width,height].every(n => Number.isInteger(n) && n > 0 && n <= 4096) ||
        width * height > 4194304 ||
        ![a,b].every(p => Array.isArray(p) && p.length === 2 &&
          p.every((v,i) => Number.isInteger(v) && v >= 0 && v < (i ? height : width))))
      throw new RangeError("矩形须在图内，角点使用整数像素坐标");
    return {
      x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]),
      width: Math.abs(a[0] - b[0]) + 1, height: Math.abs(a[1] - b[1]) + 1,
    };
  }

  function region(width, height, a, b, read) {
    const rect = rectangle(width, height, a, b);
    const {x, y, width:w, height:h} = rect;
    const bins = histograms(), count = w * h;
    // Limit each RGBA readback to 1 MiB. Never retain the pixel buffer.
    const rows = Math.floor(262144 / w);
    for (let offset = 0; offset < h; offset += rows) {
      const n = Math.min(rows, h - offset);
      const pixels = read(x, y + offset, w, n);
      if (pixels.length !== 4 * w * n) throw new RangeError("矩形像素读取不完整");
      for (let j = 0; j < n; j++) accumulateRow(bins, pixels, 4*w*j, w);
    }
    return {
      rect, pixel_count: count, planes: planesFor(bins, count),
      histograms: Object.fromEntries(Object.entries(bins).map(([k,v]) => [k, Array.from(v)])),
    };
  }

  function measure(rgba, w, h) {
    const count = w * h, bins = histograms();
    // Only three grayscale rows are needed for a 4-neighbour Laplacian.
    const rows = Array.from({length: 3}, () => new Uint8Array(w));
    let sum = 0, sum2 = 0;
    for (let y = 0; y < h; y++) {
      const row = rows[y % 3];
      accumulateRow(bins, rgba, 4*w*y, w, row);
      if (y < 2) continue;
      const prev = rows[(y + 1) % 3], mid = rows[(y + 2) % 3];
      for (let x = 1; x < w - 1; x++) {
        const d = prev[x] + mid[x - 1] + mid[x + 1] + row[x] - 4 * mid[x];
        sum += d; sum2 += d * d;
      }
    }
    const n = Math.max(0, w - 2) * Math.max(0, h - 2);
    const planes = planesFor(bins, count);
    return {bins, report: {
      width: w, height: h, planes, laplacian_interior_pixels: n,
      gray_laplacian_variance: n ? Math.max(0, sum2 / n - (sum / n) ** 2) : null,
    }};
  }
  // Preview indices are zero-based. Final ignores the editor's selection.
  function comparisonStep(steps, preview) {
    const enabled = step => step.enabled;
    const target = preview < 0 ? steps.findLastIndex(enabled) : preview;
    if (target < 0) return null;
    const previous = steps.slice(0, target).findLastIndex(enabled);
    return {target, previous, enabled: steps[target].enabled};
  }
  return {measure, luminance, comparisonStep, rectangle, region};
})();
if (typeof module !== "undefined" && module.exports) module.exports = labImageStats;
