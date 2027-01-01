"use strict";
(() => {
  const dialog = $("recipeShelf"), list = $("shelfList"), field = $("shelfName"), status = $("shelfStatus");
  let rows = [], session = 0, busy = false, readable = false;
  function controls() {
    const selected = !!rows.find(r => r.name === list.value);
    $("shelfSave").disabled = busy || !readable || !field.value.trim() || !ops || $("save").disabled;
    $("shelfExport").disabled = busy || !readable || !rows.length;
    $("shelfImport").disabled = busy || !readable;
    $("shelfLoad").disabled = busy || !selected || !ops;
    $("shelfRemove").disabled = busy || !selected;
  }
  function feedback(e) {
    return e.name === "SecurityError" || e.name === "QuotaExceededError"
      ? "浏览器未允许本地存储或空间已满；可改用「保存配方」下载 JSON。"
      : e.message;
  }
  function refresh(preferred = list.value) {
    rows = []; readable = false;
    try {
      rows = labShelf.read(localStorage); readable = true;
      status.textContent = rows.length ? "已保存 " + rows.length + " / 16 份。应用可撤销，不替换主图或参考图。" : "还没有已存配方。";
    } catch (e) { status.textContent = feedback(e); }
    list.replaceChildren(...rows.map(r => new Option(r.name, r.name)));
    if (rows.some(r => r.name === preferred)) list.value = preferred;
    list.disabled = !rows.length;
    controls();
  }
  async function action(fn) {
    if (busy) return;
    const id = session;
    busy = true; controls();
    try { await fn(() => id === session && dialog.open); }
    catch (e) { if (id === session && dialog.open) { refresh(); status.textContent = feedback(e); } }
    finally { if (id === session) { busy = false; controls(); } }
  }
  // Serialize cross-tab edits and re-read the latest contents inside the lock.
  function edit(fn) {
    if (!navigator.locks) throw Error("此浏览器不支持安全的跨标签页保存；请使用本机较新版 Chromium，或下载 JSON。");
    return navigator.locks.request(labShelf.key, fn);
  }
  $("openShelf").onclick = () => { session++; busy = false; field.value = ""; refresh(); dialog.showModal(); };
  $("closeShelf").onclick = () => dialog.close();
  dialog.addEventListener("close", () => { session++; busy = false; });
  field.oninput = list.onchange = controls;
  window.addEventListener("storage", e => {
    if (dialog.open && (e.key === labShelf.key || e.key === null)) refresh();
  });
  $("shelfSave").onclick = () => action(async active => {
    const n = labShelf.name(field.value), rev = revision;
    const checked = await request("recipe", JSON.stringify(recipe()));
    await edit(() => {
      if (!active()) return;
      if (rev !== revision) throw Error("当前配方已改动，请重新保存。");
      labShelf.add(localStorage, n, checked);
      field.value = ""; refresh(n); status.textContent = "已保存「" + n + "」。";
    });
  });
  $("shelfLoad").onclick = () => action(async active => {
    const n = list.value, selected = labShelf.read(localStorage).find(v => v.name === n);
    if (!selected) throw Error("这份配方已删除，请重新选择。");
    const ok = await loadRecipe(new Blob([JSON.stringify(selected.recipe)]), {preserveReference:true, stillCurrent:active});
    if (active() && ok) { dialog.close(); notice("已应用「" + n + "」，图片未更换；可撤销。"); }
    else if (active()) status.textContent = "编辑已变动，未应用配方。";
  });
  const validate = r => request("recipe", JSON.stringify(r));
  $("shelfExport").onclick = () => action(async active => {
    const json = await labShelf.backup(localStorage, validate);
    if (!active()) return;
    save("opencv-lab-recipe-shelf.json", json, "application/json");
    status.textContent = "已导出配方库；不含图片或文件路径。";
  });
  $("shelfImport").onclick = () => $("shelfBackupFile").click();
  $("shelfBackupFile").onchange = () => {
    const file = $("shelfBackupFile").files[0];
    $("shelfBackupFile").value = "";
    if (!file) return;
    action(async active => {
      if (file.size > labShelf.backupLimit) throw Error("备份文件过大。");
      const incoming = labShelf.parseBackup(await file.text());
      await edit(async () => {
        if (!active()) return;
        const count = await labShelf.merge(localStorage, incoming, validate, active);
        if (active()) {
          refresh(); status.textContent = "已导入 " + count + " 份配方，当前流水线未改动。";
        }
      });
    });
  };
  $("shelfRemove").onclick = () => action(async active => {
    const selected = rows.find(v => v.name === list.value);
    if (!selected || !window.confirm("从此浏览器删除「" + selected.name + "」？当前流水线不受影响。")) return;
    await edit(() => {
      if (!active()) return;
      labShelf.remove(localStorage, selected); refresh();
      status.textContent = "已删除「" + selected.name + "」，当前流水线未改动。";
    });
  });
})();
