"use strict";
// Native-coordinate scanlines; never stretch an image to sample it.
const labLineProfile = (() => {
  const {luminance} = typeof module !== "undefined" && module.exports
    ? require("./analysis-metrics.js") : labImageStats;
  const coordinate = (i, source, target) =>
    source <= 1 ? 0 : Math.round(i * (target - 1) / (source - 1));

  function values(bytes, channel) {
    const out = new Uint8Array(bytes.length / 4);
    const c = {r: 0, g: 1, b: 2}[channel];
    for (let i = 0, p = 0; i < out.length; i++, p += 4) {
      out[i] = !bytes[p + 3] ? 0 : c === undefined
        ? luminance(bytes[p], bytes[p+1], bytes[p+2])
        : bytes[p+c];
    }
    return out;
  }

  // Uniform positions along the ideal segment. Round each absolute coordinate
  // to its nearest pixel centre (ties go up), even when traversing backwards.
  function segment(width, height, start, end) {
    if (![width, height].every(n => Number.isInteger(n) && n >= 1 && n <= 4096) ||
        ![start, end].every(p => Array.isArray(p) && p.length === 2 &&
          p.every((v, i) => Number.isInteger(v) && v >= 0 && v < (i ? height : width))))
      throw new RangeError("端点须为图内整数像素坐标");
    const dx = end[0] - start[0], dy = end[1] - start[1];
    const steps = Math.max(Math.abs(dx), Math.abs(dy)), length = Math.hypot(dx, dy);
    if (!steps) return {width, height, length, points: [{x: start[0], y: start[1], distance: 0}]};
    const points = Array.from({length: steps + 1}, (_, i) => ({
      x: Math.round((start[0] * (steps - i) + end[0] * i) / steps),
      y: Math.round((start[1] * (steps - i) + end[1] * i) / steps),
      distance: length * (i / steps),
    }));
    return {width, height, length, points};
  }

  function segmentCsv(line) {
    const {image, step, width, height, points, channels} = line;
    const rows = ["image,step,width,height,index,distance_px,x,y,gray,b,g,r"];
    points.forEach(({distance, x, y}, i) => {
      rows.push([image, step, width, height, i, distance, x, y,
        channels.gray[i], channels.b[i], channels.g[i], channels.r[i]].join(","));
    });
    return rows.join("\r\n") + "\r\n";
  }

  function csv(pair) {
    const lines = ["image,axis,channel,x,y,value"];
    for (const key of [pair.baseline || "original", "result"]) {
      const {fixed, samples} = pair[key];
      samples.forEach((v, i) => {
        const [x, y] = pair.axis === "row" ? [i, fixed] : [fixed, i];
        lines.push([key, pair.axis, pair.channel, x, y, v].join(","));
      });
    }
    return lines.join("\r\n") + "\r\n";
  }
  return {coordinate, values, csv, segment, segmentCsv};
})();
if (typeof module !== "undefined" && module.exports) module.exports = labLineProfile;
