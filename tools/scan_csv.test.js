"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const scanCsv = require("../static/scan-csv.js");

test("wide table preserves scalar semantics, step identity and input order", () => {
  const m = (step, value) => ({step, op: "op", field: "n", value});
  const row = (x, measurements, error) => ({
    parameters: {x}, status: error ? "error" : "ok", ms: error ? null : 0,
    measurements, error, image: "SECRET_IMAGE",
  });
  const report = {status: "stopped", planned: 5, scanStep: 1, scanOp: "中文",
    axes: ["x"], results: [row(-2,[m(1,null),m(2,0)]),row(-3,[m(2,-4)]),
      row(0,[], '  =中文,"quoted"\n下一行')], baseRecipe: "SECRET_RECIPE"};
  const before = structuredClone(report);
  assert.equal(scanCsv(report), '\uFEFFtrial,scan_status,planned,scan_step,scan_op,axis:x,status,ms,error,metric:1:op:n,metric:2:op:n\r\n'
    + '1,stopped,5,1,中文,-2,ok,0,,null,0\r\n'
    + '2,stopped,5,1,中文,-3,ok,0,,,-4\r\n'
    + '3,stopped,5,1,中文,0,error,,"\'  =中文,""quoted""\n下一行",,\r\n');
  assert.deepEqual(report,before);
});

test("spreadsheet-active text is escaped, including whitespace-prefixed and fullwidth forms", () => {
  for (const error of ["=1", "+1", "-3", "@x", "  =1", "\tcmd", "\uFEFF@x", "＝1", "－1"]) {
    const report = {status:"complete", planned:1, scanStep:1, scanOp:"test", axes:[],
      results:[{parameters:{},status:"error",ms:null,error,measurements:[]}]};
    assert.ok(scanCsv(report).endsWith(",error,,'" + error + "\r\n"));
  }
});

test("axis keys and qualified metric keys cannot collide with fixed columns or each other", () => {
  const csv = scanCsv({status:"complete",planned:1,scanStep:2,scanOp:"test",axes:["status","a,b"],
    results:[{parameters:{status:1,"a,b":2},status:"ok",ms:4,
      measurements: [{step:2,op:"a:b",field:"c",value:1},{step:2,op:"a",field:"b:c",value:2}]}]});
  assert.match(csv, /axis:status,"axis:a,b",status,ms,error,metric:2:a%3Ab:c,metric:2:a:b%3Ac/);
});
