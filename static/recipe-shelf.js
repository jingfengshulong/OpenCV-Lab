// Store only validated recipe payloads. Never mix these with the tab's asset/session cache.
"use strict";
const labShelf = (() => {
  const key = "cv-lab-named-recipes-v1", limit = 16, byteLimit = 512 * 1024;
  const size = (s) => new TextEncoder().encode(s).length;
  function name(value) {
    const n = typeof value === "string" && value.normalize("NFC").trim();
    if (!n || n.length > 48 || /[\u0000-\u001f\u007f]/u.test(n)) throw Error("请输入 1–48 字的有效名称");
    return n;
  }
  function recipeOK(r) {
    return r && r.version === 1 && Array.isArray(r.steps) && r.steps.length <= 16 &&
      Object.keys(r).every(k => k === "version" || k === "steps") &&
      r.steps.every(s => s && typeof s.op === "string" && typeof s.enabled === "boolean" &&
        s.params && typeof s.params === "object" && !Array.isArray(s.params) &&
        Object.keys(s).every(k => ["op", "params", "enabled"].includes(k))) &&
      size(JSON.stringify(r)) <= 64000;
  }
  const format = "opencv-lab-recipe-shelf", backupLimit = byteLimit + 128;
  function checkRows(rows) {
    if (!Array.isArray(rows) || rows.length > limit) throw Error("配方库最多 16 份。");
    const names = new Set();
    for (const v of rows) {
      if (!v || Object.keys(v).length !== 2 || name(v.name) !== v.name || !recipeOK(v.recipe))
        throw Error("配方记录名称、格式或大小无效。");
      if (names.has(v.name)) throw Error("配方名称重复：「" + v.name + "」。");
      names.add(v.name);
    }
    if (size(JSON.stringify(rows)) > byteLimit) throw Error("配方库上限 512 KiB。");
    return rows;
  }
  function parseBackup(raw) {
    if (typeof raw !== "string" || raw.length > backupLimit || size(raw) > backupLimit)
      throw Error("备份文件过大。");
    let b;
    try { b = JSON.parse(raw); } catch { throw Error("备份不是有效的 JSON。"); }
    if (!b || b.format !== format || b.version !== 1 || Object.keys(b).length !== 3)
      throw Error("不是受支持的配方库备份。");
    return checkRows(b.recipes);
  }
  async function validated(rows, validate) {
    const checked = [];
    for (const {name, recipe} of rows) {
      try { checked.push({name, recipe:await validate(recipe)}); }
      catch (err) { throw Error("「" + name + "」未通过配方验证：" + err.message); }
    }
    return checkRows(checked);
  }
  async function backup(store, validate) {
    const recipes = await validated(read(store), validate);
    return JSON.stringify({format, version:1, recipes});
  }
  // Caller holds the same origin-wide lock used by add/remove. Only setItem commits.
  async function merge(store, incoming, validate, active) {
    const current = read(store);
    checkRows(incoming);
    const known = new Set(current.map(v => v.name));
    for (const v of incoming) if (known.has(v.name))
      throw Error("此名称已存在：「" + v.name + "」。整份备份均未导入。");
    checkRows([...current, ...incoming]);
    await validated(current, validate);  // Never rewrite a shelf with unknown/broken operators.
    const checked = await validated(incoming, validate);
    const rows = checkRows([...current, ...checked]);
    if (active() && checked.length) store.setItem(key, JSON.stringify(rows));
    return checked.length;
  }
  function read(store) {
    const raw = store.getItem(key);
    if (raw === null) return [];
    try {
      if (raw.length > byteLimit || size(raw) > byteLimit) throw Error();
      return checkRows(JSON.parse(raw));
    } catch { throw Error("本地配方记录无法读取，已保留原数据，不会覆盖。"); }
  }
  function add(store, title, recipe) {
    const n = name(title), rows = read(store);
    if (!recipeOK(recipe)) throw Error("配方格式或大小超限");
    if (rows.some(v => v.name === n)) throw Error("此名称已存在，请换一个名称。");
    if (rows.length >= limit) throw Error("最多保存 16 份；请先删除不用的配方。");
    const raw = JSON.stringify([...rows, {name:n, recipe}]);
    if (size(raw) > byteLimit) throw Error("配方库上限 512 KiB，请先删除不用的配方。");
    store.setItem(key, raw);
    return n;
  }
  function remove(store, selected) {
    const rows = read(store), index = rows.findIndex(v => v.name === selected.name);
    if (index < 0 || JSON.stringify(rows[index]) !== JSON.stringify(selected))
      throw Error("这份配方已变动，请重新选择。");
    rows.splice(index, 1);
    store.setItem(key, JSON.stringify(rows));
  }
  return {key, read, add, remove, name, backupLimit, parseBackup, backup, merge};
})();
if (typeof module !== "undefined" && module.exports) module.exports = labShelf;
