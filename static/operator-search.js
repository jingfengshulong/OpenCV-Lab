"use strict";
// Only registered metadata is searchable; a gallery card may add its displayed values.
const labOperatorSearch = (() => {
  const fold = (text) => text.normalize("NFKC").toLowerCase();
  const compact = (id) => id.replace(/[_-]/g, "");
  const index = new WeakMap();
  function fields(op) {
    if (!index.has(op)) {
      const keys = [op.fn, op.id, ...op.params.map((p) => p.key)].map(fold);
      const text = [op.title, op.cat, op.desc, op.out, ...op.params.map((p) => p.label)]
        .map(fold).concat(keys);
      index.set(op, { text, identifiers: keys.map(compact) });
    }
    return index.get(op);
  }
  function compile(query) {
    const words = fold(query).trim().split(/\s+/).filter(Boolean);
    if (!words.length) return () => true;
    const terms = [...new Set(words)].map((word) => ({
      word,
      // Only fold separators inside identifiers. Literal parameters like sigma=-1
      // and punctuation-only queries must not silently turn into different filters.
      id: /^(?:cv2\.)?[a-z][a-z0-9]*(?:[_-][a-z0-9]+)*$/.test(word) ? compact(word) : null,
    }));
    return (op, cardText = "") => {
      const { text, identifiers } = fields(op);
      const extra = fold(cardText);
      return terms.every(({ word, id }) =>
        text.some((s) => s.includes(word)) || extra.includes(word) ||
        (id !== null && identifiers.some((s) => s.includes(id))),
      );
    };
  }
  return { compile };
})();
if (typeof module !== "undefined" && module.exports) module.exports = labOperatorSearch;
