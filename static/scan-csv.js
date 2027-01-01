"use strict";
// Wide table: the metric columns are the union of observed (step, op, field)
// triples, in first-seen order. Only scalar report data leaves the browser.
function scanCsv(report) {
  const column = (m) =>
    `metric:${m.step}:${encodeURIComponent(m.op)}:${encodeURIComponent(m.field)}`;
  const metrics = new Set(report.results.flatMap(r => r.measurements.map(column)));
  const header = ["trial", "scan_status", "planned", "scan_step", "scan_op",
    ...report.axes.map(k => "axis:" + k), "status", "ms", "error", ...metrics];

  function cell(value) {
    if (value == null) return "";
    if (typeof value === "number") return String(value);
    let s = String(value);
    // Spreadsheet formula triggers may follow whitespace or invisible controls.
    // Quoting alone does not force a spreadsheet cell to be treated as text.
    if (/^[\s\p{Cf}\p{Cc}]*[=+@\-＝＋＠－]/u.test(s) || /^[\t\r\n]/.test(s))
      s = "'" + s;
    return /[",\r\n]/.test(s) ? '"' + s.replaceAll('"', '""') + '"' : s;
  }
  const rows = report.results.map((row, i) => {
    const values = new Map(row.measurements.map(m => [column(m), m.value]));
    return [i + 1, report.status, report.planned, report.scanStep, report.scanOp,
      ...report.axes.map(k => row.parameters[k]), row.status, row.ms, row.error,
      ...Array.from(metrics, key => values.has(key) && values.get(key) === null
        ? "null" : values.get(key))];
  });
  // BOM lets Windows Excel detect UTF-8; RFC-style CRLF records.
  return "\uFEFF" + [header, ...rows].map(r => r.map(cell).join(",")).join("\r\n") + "\r\n";
}
if (typeof module !== "undefined" && module.exports) module.exports = scanCsv;
