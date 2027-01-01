"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const labEditGroups = require("../static/edit-groups.js");

test("one undo group per drag even after long pauses and immediate pointer reuse", () => {
  const groups = labEditGroups();
  const slider = Symbol();
  const key = () => groups.key(slider, "0-percent");
  assert.equal(groups.starts(key(), 0), true);
  groups.begin(slider, 1);
  assert.equal(groups.starts(key(), 10), true);
  groups.end(2); // A different pointer lifted.
  assert.equal(groups.starts(key(), 5010), false);
  groups.end(1);
  assert.equal(key(), "0-percent");
  groups.begin(slider, 1);
  assert.equal(groups.starts(key(), 5011), true);
  groups.end(); // Window blur.
  assert.equal(groups.starts(key(), 5012), true);
});

test("rebuilt controls and undo or project restore do not inherit an active gesture", () => {
  const groups = labEditGroups();
  const slider = Symbol();
  groups.begin(slider, 3);
  assert.equal(groups.key(Symbol(), "0-x"), "0-x");
  groups.starts("0-x", 10);
  groups.reset();
  assert.equal(groups.key(slider, "0-x"), "0-x");
  assert.equal(groups.starts("0-x", 11), true);
});

test("typing still merges within 500 ms only for the same field and step", () => {
  const groups = labEditGroups();
  assert.equal(groups.starts("0-x", 0), true);
  assert.equal(groups.starts("0-x", 500), false);
  assert.equal(groups.starts("0-x", 1001), true);
  assert.equal(groups.starts("0-y", 1002), true);
  assert.equal(groups.starts("1-y", 1003), true);
  assert.equal(groups.starts("", 1004), true);
  assert.equal(groups.starts("", 1005), true);
});
