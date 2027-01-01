"use strict";

// Only the latest edit and the active pointer matter. Never store DOM nodes
// or gesture metadata in snapshots, recipes or session storage.
function labEditGroups() {
  let last, time, drag;
  return {
    begin(control, pointerId) {
      drag = { control, pointerId, key: Symbol("slider drag") };
    },
    end(pointerId) {
      if (pointerId === undefined || drag?.pointerId === pointerId) drag = null;
    },
    key(control, fallback) {
      return drag && drag.control === control ? drag.key : fallback;
    },
    starts(key, now) {
      const fresh = !key || key !== last ||
        (typeof key !== "symbol" && now - time > 500);
      last = key;
      time = now;
      return fresh;
    },
    reset() {
      last = drag = null;
    },
  };
}
if (typeof module !== "undefined") module.exports = labEditGroups;
