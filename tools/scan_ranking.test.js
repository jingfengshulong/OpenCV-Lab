"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {rank} = require("../static/scan-ranking.js");
const metric = {step: 2, op: "test", field: "x"};
const ok = (value, step = 2) => ({status: "ok", measurements: [{...metric, step, value}]});
test("finite values only; stable ties, signed values, zero and excluded counts", () => {
  const rows = [ok(0), ok(null), ok(9), ok(9), ok(-1), ok(NaN), ok(Infinity),
    ok("5"), ok(12, 1), {status: "error", measurements: [{...metric, value: 100}]}];
  const copy = structuredClone(rows);
  const high = rank(rows, 12, metric, "high"), low = rank(rows, 12, metric, "low");
  assert.deepEqual(high.candidates.map(x => x.index), [2, 3, 0, 4]);
  assert.deepEqual(low.candidates.map(x => x.index), [4, 0, 2, 3]);
  assert.deepEqual(high.counts, {missing: 1, undefined: 4, error: 1, unrun: 2});
  assert.deepEqual(rows, copy);
});
test("all undefined/null PSNR cannot win in either direction", () => {
  for (const direction of ["high", "low"]) {
    assert.deepEqual(rank([ok(null)], 1, metric, direction).candidates, []);
  }
});
test("heatmap scales actual finite values in input order; no imputation", () => {
  const {heatmap} = require("../static/scan-ranking.js");
  const rows = [ok(3), ok(-2), ok(0), ok(null), ok(NaN), ok(5, 8), {status: "error"}];
  const original = structuredClone(rows);
  const m = heatmap(rows, 8, metric);
  assert.deepEqual([m.min, m.max], [-2, 3]);
  assert.deepEqual(m.cells.map(c => c.state),
    ["value", "value", "value", "undefined", "undefined", "missing", "error", "unrun"]);
  assert.deepEqual(m.cells.slice(0,3).map(c => c.shade), [1, 0, 0.4]);
  assert.deepEqual(rows, original);
  assert.deepEqual(heatmap([ok(42), ok(42)], 2, metric).cells.map(c => c.shade), [0.5, 0.5]);
  assert.deepEqual(heatmap([], 1, metric), {min:null, max:null, cells:[{state:"unrun"}]});
  const large = Number.MAX_VALUE;
  assert.deepEqual(heatmap([ok(-large), ok(0), ok(large)], 3, metric).cells.map(c => c.shade), [0,0.5,1]);
});
