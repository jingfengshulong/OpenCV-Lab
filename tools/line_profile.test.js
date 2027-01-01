"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {coordinate, values, csv} = require("../static/line-profile.js");
test("maps native pixel centres across unequal line counts, ties upwards; singletons anchored at zero", () => {
  assert.deepEqual([0,1,2,3,4].map(i=>coordinate(i,5,3)), [0,1,1,2,2]);
  assert.equal(coordinate(0,1,20),0); assert.equal(coordinate(8,9,1),0);
});
test("native sampled scanline respects color order, luminance and transparent black", () => {
  const b = [255,0,0,255, 0,255,0,255, 0,0,255,255, 200,22,5,0];
  assert.deepEqual([...values(b,"gray")],[76,150,29,0]);
  for (const [c,a] of Object.entries({r:[255,0,0,0],g:[0,255,0,0],b:[0,0,255,0]}))
    assert.deepEqual([...values(b,c)],a);
});
test("CSV preserves independent native coordinates and all samples on both axes", () => {
  const pair = {axis:"column",channel:"b",original:{fixed:2,samples:[20,49,88]},result:{fixed:1,samples:[64]}};
  const head = "image,axis,channel,x,y,value\r\n";
  assert.equal(csv(pair), head+"original,column,b,2,0,20\r\noriginal,column,b,2,1,49\r\noriginal,column,b,2,2,88\r\nresult,column,b,1,0,64\r\n");
  pair.axis="row"; assert.ok(csv(pair).endsWith("result,row,b,0,1,64\r\n"));
});
test("step input CSV distinguishes the actual input and preserves native sample counts", () => {
  const pair = {axis:"row",channel:"gray",baseline:"step_input",
    step_input:{fixed:1,samples:[0,127,255]},result:{fixed:0,samples:[88]}};
  assert.deepEqual(csv(pair).trim().split("\r\n").slice(1), [
    "step_input,row,gray,0,1,0", "step_input,row,gray,1,1,127",
    "step_input,row,gray,2,1,255", "result,row,gray,0,0,88",
  ]);
});

const {segment, segmentCsv} = require("../static/line-profile.js");
test("segment samples the dominant axis, rounds ties upwards and reverses exactly", () => {
  const s = segment(7, 9, [1,6], [5,4]);
  assert.deepEqual(s.points.map(p=>[p.x,p.y]), [[1,6],[2,6],[3,5],[4,5],[5,4]]);
  assert.equal(s.points[2].distance, Math.sqrt(5));
  assert.equal(s.length, Math.sqrt(20));
  for (const [x,y] of [[0,0],[2,8],[2,0],[6,7],[0,4],[3,7],[6,4],[6,0]]) {
    const a = segment(7,9,[3,4],[x,y]), b = segment(7,9,[x,y],[3,4]);
    assert.equal(a.points.length, Math.max(Math.abs(x-3),Math.abs(y-4))+1);
    assert.equal(a.points.at(-1).distance, a.length);
    a.points.forEach((p,i) => {
      const q = b.points.at(-1-i);
      assert.deepEqual([p.x,p.y],[q.x,q.y]);
      assert.ok(Math.abs(p.distance+q.distance-a.length) < 1e-12);
    });
  }
});
test("single point at a nonzero corner, degenerate grids and sample limits", () => {
  assert.deepEqual(segment(9,7,[8,6],[8,6]).points, [{x:8,y:6,distance:0}]);
  assert.equal(segment(1,4096,[0,4095],[0,0]).points.length,4096);
  assert.equal(segment(4096,1,[0,0],[4095,0]).length,4095);
  for (const end of [[2,0],[-1,0],[0,2],[0,0.5],[1,NaN],null])
    assert.throws(()=>segment(2,2,[0,0],end), RangeError);
  assert.throws(()=>segment(4097,1,[0,0],[4096,0]), RangeError);
});
test("segment CSV reports actual pixels, ideal distance and every plane", () => {
  const line = segment(2,2,[1,1],[0,0]);
  const bytes = [255,0,0,255, 180,190,200,0];
  line.channels = Object.fromEntries(["gray","r","g","b"].map(k=>[k,values(bytes,k)]));
  assert.equal(segmentCsv({...line,image:"step_input",step:3}),
    "image,step,width,height,index,distance_px,x,y,gray,b,g,r\r\n"+
    "step_input,3,2,2,0,0,1,1,76,0,0,255\r\n"+
    "step_input,3,2,2,1,"+Math.SQRT2+",0,0,0,0,0,0\r\n");
});
