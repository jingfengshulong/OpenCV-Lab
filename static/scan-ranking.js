"use strict";
// Row order is the scan/export order; only the new array of candidates is sorted.
const labScanRanking = (() => {
  const metricKey = (m) => JSON.stringify([m.step, m.op, m.field]);
  function reading(measurements, metric) {
    if (!metric) return { measurement: "no-metric", value: null };
    const found = measurements.find((m) => metricKey(m) === metricKey(metric));
    if (!found) return { measurement: "missing", value: null };
    return { measurement: found.value === null ? "undefined" : "value", value: found.value };
  }
  function rank(rows, planned, metric, direction) {
    const candidates = [], counts = { missing: 0, undefined: 0, error: 0, unrun: planned - rows.length };
    rows.forEach((row, index) => {
      if (row.status !== "ok") { counts.error++; return; }
      const { measurement, value } = reading(row.measurements, metric);
      if (measurement === "missing" || measurement === "no-metric") counts.missing++;
      else if (!Number.isFinite(value)) counts.undefined++;
      else candidates.push({ index, value });
    });
    candidates.sort((a, b) => (direction === "low" ? a.value - b.value : b.value - a.value) || a.index - b.index);
    return { candidates, counts };
  }
  // Never reorder or impute cells: stopped scans can have an unreturned tail.
  function heatmap(rows, planned, metric) {
    const cells = Array.from({ length: planned }, (_, i) => {
      const row = rows[i];
      if (!row) return { state: "unrun" };
      if (row.status !== "ok") return { state: "error" };
      const { measurement, value } = reading(row.measurements, metric);
      if (measurement === "missing") return { state: "missing" };
      return Number.isFinite(value) ? { state: "value", value } : { state: "undefined" };
    });
    const finite = cells.filter(c => c.state === "value").map(c => c.value);
    if (!finite.length) return { cells, min: null, max: null };
    const min = Math.min(...finite), max = Math.max(...finite), span = max - min;
    for (const c of cells) if (c.state === "value") {
      c.shade = min === max ? 0.5 : Number.isFinite(span) ? (c.value - min) / span
        : (c.value / 2 - min / 2) / (max / 2 - min / 2);
    }
    return { cells, min, max };
  }
  return { metricKey, reading, rank, heatmap };
})();
if (typeof module !== "undefined" && module.exports) module.exports = labScanRanking;
