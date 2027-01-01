"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {measure} = require("../static/analysis-metrics.js");
function image(w, h, pixel) {
  const bytes = new Uint8Array(4 * w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++)
    bytes.set(pixel(x, y), 4 * (w * y + x));
  return measure(bytes, w, h);
}
test("constant gray: flat range and zero interior Laplacian", () => {
  const s = image(5, 3, () => [17, 17, 17, 255]).report;
  assert.deepEqual(s.planes.gray, {minimum:17, maximum:17, mean:17, std:0,
    p05:17, p95:17, p95_minus_p05:0, fraction_at_0:0, fraction_at_255:0});
  assert.equal(s.laplacian_interior_pixels, 3);
  assert.equal(s.gray_laplacian_variance, 0);
});
test("two signed edge responses in each interior row; no reflected boundary", () => {
  const s = image(6, 4, (x) => x < 3 ? [0,0,0,255] : [255,255,255,255]).report;
  assert.equal(s.gray_laplacian_variance, 255 ** 2 / 2);
  assert.equal(s.planes.gray.std,127.5);
  assert.equal(s.planes.gray.fraction_at_255,0.5);
  assert.equal(s.planes.gray.fraction_at_0,0.5);
});
test("nearest rank at exact endpoints; transparent counts as black in all channels", () => {
  const m = image(20, 1, (x) => x === 0 ? [255,14,255,0] : x === 19 ? [255,0,0,255] : [128,128,128,255]);
  const {report:s, bins} = m;
  assert.equal(s.planes.gray.p05, 0);
  assert.equal(s.planes.r.p95, 128);
  assert.equal(s.planes.r.p95_minus_p05,128);
  assert.equal(s.planes.gray.fraction_at_0, 0.05);
  assert.equal(s.planes.r.fraction_at_255, 0.05);
  assert.equal(bins.gray[76], 1);
  assert.equal(s.gray_laplacian_variance, null);
  assert.equal(s.laplacian_interior_pixels, 0);
});
test("one interior sample has zero population variance, thin images have none", () => {
  assert.equal(image(3,3,(x,y) => [0,x*y,0,255]).report.gray_laplacian_variance,0);
  assert.equal(image(1,5,() => [255,0,0,255]).report.gray_laplacian_variance,null);
});
test("step input follows the displayed output, including bypassed and empty pipelines", () => {
  const {comparisonStep} = require("../static/analysis-metrics.js");
  const steps = [false, true, false, true, false].map(enabled => ({enabled}));
  assert.deepEqual(comparisonStep(steps, -1), {target:3, previous:1, enabled:true});
  assert.deepEqual(comparisonStep(steps, 2), {target:2, previous:1, enabled:false});
  assert.deepEqual(comparisonStep(steps, 1), {target:1, previous:-1, enabled:true});
  assert.deepEqual(comparisonStep(steps, 0), {target:0, previous:-1, enabled:false});
  assert.equal(comparisonStep(steps.slice(0,1), -1), null);
  assert.equal(comparisonStep([], -1), null);
});

const {rectangle, region} = require("../static/analysis-metrics.js");
test("closed ROI with reversed corners reads only the selected pixels", () => {
  const roi = region(10, 7, [9, 5], [8, 6], (x,y,w,h) => {
    assert.deepEqual([x,y,w,h], [8,5,2,2]);
    return Uint8Array.of(255,0,0,255, 0,255,0,255, 0,0,255,255, 255,254,253,0);
  });
  assert.deepEqual(roi.rect, {x:8,y:5,width:2,height:2});
  assert.equal(roi.pixel_count,4);
  const data = JSON.parse(JSON.stringify(roi));
  for (const [key, expected] of Object.entries({gray:[0,29,76,150], b:[0,0,0,255],
    g:[0,0,0,255], r:[0,0,0,255]})) {
    const bins = Array(256).fill(0);
    expected.forEach(v => bins[v]++);
    assert.deepEqual(data.histograms[key],bins);
    const p = data.planes[key], mean = expected.reduce((a,b)=>a+b)/4;
    assert.deepEqual([p.minimum,p.maximum,p.mean],[0,expected[3],mean]);
    assert.equal(p.std, Math.sqrt(expected.reduce((s,v)=>s+(v-mean)**2,0)/4));
  }
});
test("single gray pixel and invalid ROI boundaries", () => {
  const roi = region(17, 7, [16,6],[16,6],()=>[81,81,81,255]);
  assert.equal(roi.pixel_count,1);
  for (const key of ["gray","b","g","r"]) {
    assert.equal(roi.histograms[key][81],1);
    assert.equal(roi.planes[key].std,0);
    assert.equal(roi.planes[key].mean,81);
  }
  for (const b of [[-1,0],[17,0],[0,7],[0,0.5],[NaN,1],null])
    assert.throws(()=>rectangle(17,7,[0,0],b),RangeError);
  assert.throws(()=>rectangle(4096,1025,[0,0],[1,1]),RangeError);
  assert.throws(()=>region(1,1,[0,0],[0,0],()=>[]),RangeError);
});
test("ROI stripe boundaries, odd final strip and memory budget", () => {
  let next = 1, reads = 0;
  const roi = region(4096,1024,[0,1],[4095,1023],(x,y,w,h)=>{
    assert.equal(y,next);
    assert.ok(4*w*h<=1024**2);
    const bytes = new Uint8Array(4*w*h).fill(255);
    for (let j=0;j<h;j++) bytes.fill((y+j)%256,4*w*j,4*w*(j+1));
    next+=h; reads++;
    return bytes;
  });
  assert.equal(next,1024);
  assert.equal(reads,16);
  assert.equal(roi.pixel_count,4096*1023);
  assert.deepEqual(roi.histograms.gray, [3*4096,...Array(255).fill(4*4096)]);
});
