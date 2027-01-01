"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { compile } = require("../static/operator-search.js");
const op = {
  title: "双图结构相似度 SSIM", cat: "特征与轮廓", desc: "比较局部亮度", out: "灰度图",
  fn: "cv2.GaussianBlur", id: "ssim_map",
  params: [{ key: "sigma", label: "高斯标准差" }],
};
test("combine terms across fields without order, case, or width constraints", () => {
  for (const q of [" 局部  ｓｉｇｍａ ", "BLUR gaussian 标准差", "CV2.GaussianBlur 灰度"])
    assert.equal(compile(q)(op), true, q);
  assert.equal(compile("似度 不存在")(op), false);
});
test("compact separators only within identifiers and preserve literal card values", () => {
  for (const q of ["ssim_map", "SSIM-MAP", "ssimmap", "map ssim", "cv2.gaussian_blur"])
    assert.equal(compile(q)(op), true, q);
  for (const q of ["cv2.ssim_map", "局-部", "相似级", "<img>", "-", "半径", "sigma=-1"])
    assert.equal(compile(q)(op), false, q);
  assert.equal(compile("sigma=-1 局部")(op, "sigma=-1"), true);
  assert.equal(compile("sigma=-1")(op, "sigma=1"), false);
});
test("blank input matches all; distinct cards do not share variant values", () => {
  assert.equal(compile("　 \t ")(op), true);
  const match = compile("mode=闭运算");
  assert.equal(match(op, "mode=闭运算"), true);
  assert.equal(match(op, "mode=开运算"), false);
  assert.equal(match(op), false);
});
