"use strict";
const $ = (id) => document.getElementById(id);
const node = (tag, text) => {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
};
let ops,
  sample,
  original,
  current,
  params,
  zoom = 0,
  token = "sample";
let steps = [],
  selected = -1,
  intermediate = false;
let revision = 0,
  timer,
  busy = false,
  pending = false,
  importing = 0;
let templateAsset = null,
  templateSeq = 0;
let previous = null,
  undoStack = [],
  redoStack = [],
  restoring = false;
const editGroups = labEditGroups();
// A native range can be released outside the control.
for (const type of ["pointerup", "pointercancel"])
  window.addEventListener(type, e => editGroups.end(e.pointerId), true);
window.addEventListener("blur", () => editGroups.end());
// 只记录当前标签页的参数和短期随机引用，不把图片写入浏览器存储。
const sessionKey = "cv-lab-edit-11";
let checkpoint = null,
  initializing = true;
try {
  checkpoint = JSON.parse(sessionStorage.getItem(sessionKey));
} catch {}
function saveSession() {
  if (!original || !ops || initializing) return;
  try {
    sessionStorage.setItem(
      sessionKey,
      JSON.stringify({
        recipe: recipe(),
        selected,
        intermediate,
        token,
        name: $("name").textContent,
        note: sourceNote,
        patch: templateAsset
          ? {
              token: templateAsset.token,
              name: templateAsset.name,
              note: templateAsset.note,
            }
          : null,
      }),
    );
  } catch {}
}
let sourceNote = "";
let resumeNeedsFile = false;
$("resume").onclick = () => {
  if (resumeNeedsFile) $("resumeFile").click();
  else resumeEdit();
};
$("resumeFile").onchange = () => {
  const file = $("resumeFile").files[0];
  $("resumeFile").value = "";
  if (file) resumeEdit(file);
};
async function resumeEdit(file) {
  if (!checkpoint) return;
  const state = checkpoint, rev = revision,
    srcSeq = ++importing, refSeq = ++templateSeq, recipeSeq = ++loading;
  const active = () => rev === revision && srcSeq === importing &&
    refSeq === templateSeq && recipeSeq === loading;
  $("resume").disabled = true;
  try {
    const data = await request("recipe", JSON.stringify(state.recipe));
    let source;
    if (file) {
      if (file.size > 12 * 1024 * 1024) throw Error("图片不能大于 12 MiB");
      source = await request("upload", file);
    } else if (state.token === "sample") {
      source = { token: "sample", image: sample };
    } else {
      try {
        source = await request("recall", JSON.stringify({ token: state.token }));
      } catch (e) {
        if (e.status !== 404) throw e;
        if (!active()) return;
        resumeNeedsFile = true;
        $("resume").textContent = "重选原图并恢复";
        $("resume").title = "用所选图片恢复上次的配方和参数";
        notice("原图缓存已失效。配方仍在，请点「重选原图并恢复」选择 " +
          state.name + "；当前工作区尚未替换。");
        return;
      }
    }
    const patch = state.patch
      ? await request(
          "recall",
          JSON.stringify({ token: state.patch.token, kind: "template" }),
        ).catch(e => { if (e.status === 404) return null; throw e; })
      : null;
    if (!active()) return;
    templateAsset = patch
      ? { ...patch, name: state.patch.name, note: state.patch.note }
      : null;
    showTemplate();
    steps = data.steps;
    intermediate = state.intermediate === true;
    selected =
      Number.isInteger(state.selected) && steps[state.selected]
        ? state.selected
        : steps.length - 1;
    setSource(file ? source : { ...source, note: state.note }, file ? file.name : state.name);
    select(selected);
    $("resume").hidden = true;
  } catch (e) {
    if (active()) notice("未恢复编辑，当前工作区未改动 · " + e.message);
  } finally {
    $("resume").disabled = false;
  }
}
function snapshot() {
  return { steps: structuredClone(steps), selected, intermediate };
}
function rememberEdit(key) {
  const state = snapshot();
  if (
    !restoring &&
    previous &&
    JSON.stringify(previous.steps) !== JSON.stringify(steps)
  ) {
    if (editGroups.starts(key, performance.now())) undoStack.push(previous);
    if (undoStack.length > 60) undoStack.shift();
    redoStack = [];
  }
  previous = state;
  $("undo").disabled = !undoStack.length;
  $("redo").disabled = !redoStack.length;
}
function restoreEdit(from, to) {
  if (!from.length) return;
  to.push(snapshot());
  const state = from.pop();
  steps = state.steps;
  intermediate = state.intermediate;
  restoring = true;
  editGroups.reset();
  select(state.selected);
  restoring = false;
}
$("undo").onclick = () => restoreEdit(undoStack, redoStack);
$("redo").onclick = () => restoreEdit(redoStack, undoStack);
document.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.isComposing || event.altKey ||
      event.ctrlKey === event.metaKey || document.querySelector("dialog[open]") ||
      event.target.isContentEditable || event.target.closest?.("input, textarea, select"))
    return;
  const key = event.key.toLowerCase();
  const action = key === "z" ? (event.shiftKey ? "redo" : "undo") :
    key === "y" && event.ctrlKey && !event.shiftKey ? "redo" : null;
  if (action && !$(action).disabled) {
    event.preventDefault();
    $(action).click();
  }
});
function showTemplate() {
  $("thumb").hidden = $("saveTemplate").disabled = !templateAsset;
  if (!templateAsset) {
    $("thumb").removeAttribute("src");
    $("templateName").textContent = "请上传第二图，所有双图步骤共用";
    return;
  }
  const img = templateAsset.image;
  $("templateName").textContent =
    templateAsset.name +
    " · " +
    img.width +
    " × " +
    img.height +
    " · " + img.type + " · uint8" +
    (templateAsset.note ? " · 解码：" + templateAsset.note : "");
  $("thumb").src = img.url;
}
$("pickTemplate").onclick = () => $("templateFile").click();
$("templateFile").onchange = async () => {
  const file = $("templateFile").files[0];
  $("templateFile").value = "";
  if (!file) return;
  const id = ++templateSeq;
  try {
    if (file.size > 12 * 1024 * 1024) throw Error("参考图不能大于 12 MiB");
    const data = await request("template", file);
    if (id !== templateSeq) return;
    templateAsset = { ...data, name: file.name };
    showTemplate();
    schedule();
  } catch (e) {
    if (id === templateSeq) notice("参考图未替换 · " + e.message);
  }
};
async function builtInReference(token, name) {
  const data = await request(
    "recall",
    JSON.stringify({ token, kind: "template" }),
  );
  return { ...data, name };
}
$("atlasRef").onclick = async () => {
  const id = ++templateSeq;
  try {
    const ref = await builtInReference("atlas", "航图原版.png");
    if (id !== templateSeq) return;
    templateAsset = ref;
    showTemplate();
    schedule();
  } catch (e) {
    if (id === templateSeq) notice(e.message);
  }
};
const needsRef = (s) => ops.find((o) => o.id === s.op)?.external;
$("saveTemplate").onclick = () =>
  download("template.png", templateAsset.image.url);
function notice(s = "") {
  $("notice").hidden = !s;
  $("notice").textContent = s;
}
async function request(path, body, signal, asBlob = false, extraHeaders = {}) {
  const res = await fetch(
    "/api/" + path,
    body
      ? {
          signal,
          method: "POST",
          headers: {
            ...extraHeaders,
            "X-Lab": "1",
            "Content-Type":
              typeof body === "string"
                ? "application/json"
                : "application/octet-stream",
          },
          body,
        }
      : {},
  );
  if (!res.ok) {
    const error = Error((await res.json().catch(() => ({}))).error || "请求失败 " + res.status);
    error.status = res.status;
    throw error;
  }
  return asBlob ? res.blob() : res.json();
}
function download(name, href) {
  const a = node("a", "");
  a.href = href;
  a.download = name;
  a.click();
}
function save(name, text, type = "text/plain;charset=utf-8") {
  const url = URL.createObjectURL(
    new Blob([text], { type }),
  );
  download(name, url);
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
function display(id, label, image, extra = "") {
  window.labPixelProbe?.invalidate();
  $(id).src = image.url;
  $(label).textContent =
    image.width +
    " × " +
    image.height +
    " · " +
    image.type +
    " · uint8 " +
    extra;
}
function scale() {
  for (const img of [$("before"), $("after")]) {
    if (!img.naturalWidth) continue;
    const v = img.parentElement;
    const factor =
      zoom ||
      Math.min(
        (v.clientWidth - 8) / img.naturalWidth,
        (v.clientHeight - 8) / img.naturalHeight,
      );
    img.style.width = Math.max(1, img.naturalWidth * factor) + "px";
    img.style.height = Math.max(1, img.naturalHeight * factor) + "px";
    if (img.id === ($("before").offsetParent ? "before" : "after"))
      $("percent").textContent = Math.round(factor * 100) + "%";
  }
  $("fit").classList.toggle("active", !zoom);
  window.labPixelProbe?.checkGeometry();
}
for (const img of [$("before"), $("after")]) {
  img.onload = scale;
  new ResizeObserver(scale).observe(img.parentElement);
}
function magnify(n) {
  zoom = Math.max(
    0.02,
    Math.min(8, (zoom || parseInt($("percent").textContent) / 100) * n),
  );
  scale();
}
$("fit").onclick = () => {
  zoom = 0;
  scale();
};
$("plus").onclick = () => magnify(1.25);
$("minus").onclick = () => magnify(0.8);
$("percent").onclick = () => {
  zoom = 1;
  scale();
};
// Favorites are display preferences, never recipe or pipeline state.
const favoritesKey = "cv-lab-favorite-ops-v1";
let favoriteOps = new Set();
function loadFavoriteOps() {
  try {
    const raw = localStorage.getItem(favoritesKey);
    let ids;
    try { ids = JSON.parse(raw); } catch { ids = []; }
    const known = new Set(ops.map((o) => o.id));
    favoriteOps = new Set(Array.isArray(ids) ? ids.filter((id) => known.has(id)) : []);
  } catch {} // Unavailable storage leaves this tab's preference intact.
}
function paintFavorite(star) {
  const saved = favoriteOps.has(star.dataset.favorite);
  star.setAttribute("aria-pressed", String(saved));
  star.textContent = saved ? "★" : "☆";
  star.title = (saved ? "取消收藏 " : "收藏 ") + star.dataset.opTitle;
}
function favoritesChanged(star) {
  const list = $("library");
  if ($("favoritesOnly").checked) {
    const index = [...list.querySelectorAll(".op-favorite")].indexOf(star);
    library();
    if (index >= 0) {
      const stars = list.querySelectorAll(".op-favorite");
      (stars[Math.min(index, stars.length - 1)] || $("favoritesOnly")).focus();
    }
  } else list.querySelectorAll(".op-favorite").forEach(paintFavorite);
  window.galleryFavoritesChanged?.(star);
}
window.addEventListener("storage", (e) => {
  if (!ops || (e.key !== favoritesKey && e.key !== null)) return;
  loadFavoriteOps();
  favoritesChanged(null);
});
function favoriteButton(o) {
  const star = node("button", "");
  star.type = "button";
  star.className = "op-favorite";
  star.dataset.favorite = o.id;
  star.dataset.opTitle = o.title;
  star.setAttribute("aria-label", "收藏：" + o.title);
  star.onclick = () => {
    if (favoriteOps.has(o.id)) favoriteOps.delete(o.id);
    else favoriteOps.add(o.id);
    let stored = true;
    try {
      localStorage.setItem(favoritesKey, JSON.stringify([...favoriteOps]));
    } catch {
      stored = false;
    }
    $("favoriteStorageNote").hidden = $("galleryFavoriteStorageNote").hidden = stored;
    favoritesChanged(star);
  };
  paintFavorite(star);
  return star;
}
function library() {
  if (!ops) return; // 初始化完成后会按当前搜索词绘制。
  const list = $("library");
  // Rebuilding the list must not restart keyboard navigation at its first row.
  const focusKey = list.contains(document.activeElement) && document.activeElement.dataset.libraryFocus;
  let refocus;
  const matches = labOperatorSearch.compile($("search").value);
  const filtered = ops.filter(
    (o) =>
      (!$("favoritesOnly").checked || favoriteOps.has(o.id)) &&
      (!$("filter").value || o.cat === $("filter").value) &&
      matches(o),
  );
  list.replaceChildren();
  $("count").textContent = filtered.length;
  for (const cat of new Set(filtered.map((o) => o.cat))) {
    list.append(node("h3", cat));
    for (const o of filtered.filter((o) => o.cat === cat)) {
      const item = node("button", "");
      const label = node("span", o.title);
      if (o.added) label.classList.add("newOp");
      label.append(node("small", o.fn));
      item.append(label);
      item.classList.toggle("active", o === current);
      item.onclick = () => choose(o);
      const line = node("div", "");
      const plus = node("button", "＋");
      plus.title = "追加 " + o.title;
      plus.setAttribute("aria-label", plus.title);
      plus.onclick = () => choose(o, true);
      const star = favoriteButton(o);
      for (const [action, btn] of [["choose", item], ["append", plus], ["favorite", star]]) {
        btn.dataset.libraryFocus = action + ":" + o.id;
        if (btn.dataset.libraryFocus === focusKey) refocus = btn;
      }
      line.append(item, plus, star);
      list.append(line);
    }
  }
  if (!filtered.length) {
    const message = !$("favoritesOnly").checked ? "没有匹配的算子"
      : favoriteOps.size ? "当前筛选下没有收藏的算子。"
      : "还没有收藏。取消“只看收藏”，点算子旁的 ☆ 即可收藏。";
    list.append(node("p", message));
  }
  refocus?.focus({ preventScroll: true });
}
$("search").oninput = $("filter").onchange = $("favoritesOnly").onchange = library;
function defaults(o) {
  return Object.fromEntries(o.params.map((p) => [p.key, p.default]));
}
function choose(o, append = false) {
  const step = { op: o.id, enabled: true, params: defaults(o) };
  if (append || selected < 0) {
    if (steps.length >= 16) return notice("最多 16 步");
    steps.push(step);
    select(steps.length - 1);
  } else {
    steps[selected] = step;
    select(selected);
  }
}
let toneEditor = null;
function select(i) {
  toneEditor?.close();
  toneEditor = null;
  selected = i;
  current = ops.find((o) => o.id === steps[i]?.op);
  params = steps[i]?.params;
  if (!current) intermediate = false;
  $("panel").hidden = !current;
  $("reset").disabled = !current;
  $("editing").textContent = current ? "· 第 " + (i + 1) + " 步" : "";
  library();
  if (current) form();
  else $("params").replaceChildren();
  drawFlow();
  schedule();
}
function drawFlow() {
  $("total").textContent = steps.length + " / 16";
  const list = $("steps");
  const hadStepFocus = list.contains(document.activeElement);
  list.replaceChildren();
  if (!steps.length) list.append(node("p", "点击左侧算子，开始第一步。"));
  steps.forEach((step, i) => {
    const btn = node(
      "button",
      i + 1 + "　" + ops.find((o) => o.id === step.op).title,
    );
    btn.append(node("small", step.enabled ? "计算中…" : "已禁用"));
    btn.classList.toggle("active", i === selected);
    if (i === selected) btn.setAttribute("aria-current", "step");
    btn.classList.toggle("off", !step.enabled);
    btn.onclick = () => select(i);
    list.append(btn);
  });
  const active = list.querySelector(".active");
  if (active)
    list.scrollLeft =
      active.offsetLeft - list.clientWidth / 2 + active.offsetWidth / 2;
  if (hadStepFocus) (active || $("presets")).focus({ preventScroll: true });
  $("left").disabled = selected <= 0;
  $("right").disabled = selected >= steps.length - 1;
  $("enable").disabled =
    $("remove").disabled =
    $("intermediate").disabled =
      !current;
  $("enable").textContent = steps[selected]?.enabled ? "禁用" : "启用";
  $("intermediate").classList.toggle("active", intermediate);
  $("final").classList.toggle("active", !intermediate);
  $("resultTitle").textContent = intermediate
    ? "第 " + (selected + 1) + " 步输出"
    : "最终结果";
}
// The same terminal-output rule applies when appending from the gallery.
function terminalOutput(op, values) {
  return op.terminal || (op.paint && ["透明抠图", "紧裁透明", "叠加检查"].includes(values.output));
}
function duplicateRestriction() {
  if (!current) return "先选择一个步骤";
  if (steps.length >= 16) return "已满 16 步";
  if ($("params").querySelector(":invalid")) return "先修正当前参数";
  if (steps[selected].enabled && terminalOutput(current, params))
    return "此输出仅可用于末步；请先禁用或切换输出模式";
  return "";
}
$("duplicate").onclick = () => {
  const reason = duplicateRestriction();
  if (reason) return notice(reason);
  const next = [...steps];
  next.splice(selected + 1, 0, structuredClone(steps[selected]));
  if (recipeTooLarge(next))
    return notice("复制后配方过大；请先减少笔画或步骤。");
  steps = next;
  select(selected + 1);
};
function move(n) {
  const i = selected + n;
  [steps[selected], steps[i]] = [steps[i], steps[selected]];
  select(i);
}
$("left").onclick = () => move(-1);
$("right").onclick = () => move(1);
$("remove").onclick = () => {
  steps.splice(selected, 1);
  select(Math.min(steps.length - 1, selected));
};
$("enable").onclick = () => {
  const s = steps[selected];
  s.enabled = !s.enabled;
  select(selected);
};
$("intermediate").onclick = () => {
  intermediate = true;
  drawFlow();
  schedule();
};
$("final").onclick = () => {
  intermediate = false;
  drawFlow();
  schedule();
};
function recipe(items = steps) {
  return { version: 1, steps: items };
}
function recipeTooLarge(items = steps) {
  return new Blob([JSON.stringify(recipe(items))]).size > 64000;
}
$("save").onclick = () => save("recipe.json", JSON.stringify(recipe()));
$("packet").onclick = async () => {
  const id = revision;
  $("packet").disabled = true;
  try {
    const zip = await request("experiment", JSON.stringify({
      token, template: templateAsset?.token, recipe: recipe(),
    }), undefined, true);
    if (id !== revision) return;
    const url = URL.createObjectURL(zip);
    download("opencv-experiment.zip", url);
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  } catch (e) {
    if (id === revision) notice("未导出实验包 · " + e.message);
  } finally {
    if (id === revision) $("packet").disabled = false;
  }
};
$("load").onclick = () => $("json").click();
let loading = 0;
let restoringPacket = 0;
$("restorePacket").onclick = () => $("packetFile").click();
$("packetFile").onchange = async () => {
  const file = $("packetFile").files[0];
  $("packetFile").value = "";
  if (!file || !ops) return;
  const seq = ++restoringPacket, rev = revision,
    srcSeq = ++importing, refSeq = ++templateSeq, recipeSeq = ++loading;
  const active = () => rev === revision && seq === restoringPacket &&
    srcSeq === importing && refSeq === templateSeq && recipeSeq === loading;
  try {
    if (!file.size || file.size > 48 * 1024 ** 2)
      throw Error("请选择非空且不超过 48 MiB 的实验包");
    const result = await request("experiment/restore", file, undefined, false, {
      "X-Lab-Current-Source": token,
      ...(templateAsset && { "X-Lab-Current-Reference": templateAsset.token }),
    });
    if (!active()) return;
    // Commit the entire project synchronously, then invalidate/render just once.
    setSource(result.source, "input.png");
    templateAsset = result.reference ? { ...result.reference, name: "template.png" } : null;
    showTemplate();
    steps = result.steps;
    intermediate = false;
    undoStack = [];
    redoStack = [];
    previous = null;
    editGroups.reset();
    select(steps.length - 1);
    $("resume").hidden = true;
  } catch (e) {
    if (active()) notice("未恢复实验包，当前编辑未改动 · " + e.message);
  }
};
async function loadRecipe(src, { preserveReference = false, stillCurrent = () => true } = {}) {
  const seq = ++loading;
  const rev = revision;
  // Only a built-in preset may choose assets. Reserve the slots it replaces at
  // selection time: an older response must not cancel a newer pending upload.
  const demo = typeof src === "string" ? src.split("-")[0] : "";
  const pair =
    demo === "atlas" || src === "impulse-median-score" ? ["atlas", "航图原版.png"] :
    src === "motion-restore-score" ? ["demo-clean-chart", "未模糊的几何标板.png"] :
    src === "flange-mask-score" ? ["demo-flange-truth", "支架几何标注（含六孔）.png"] :
    null;
  const sourceKey = src === "impulse-median-score" ? "atlas" :
    src === "motion-restore-score" ? "blurred_chart" :
    demo === "atlas" ? "oblique" :
    ["shell", "damage", "flange"].includes(demo) ? demo : null;
  const srcSeq = sourceKey ? ++importing : importing;
  const refSeq = pair ? ++templateSeq : templateSeq;
  const active = () => seq === loading && rev === revision && stillCurrent()
    && (!sourceKey || srcSeq === importing) && (!pair || refSeq === templateSeq);
  try {
    if (src.size > 65536) throw Error("配方不能超过 64 KiB");
    const text =
      typeof src === "string"
        ? await (await fetch("/recipes/" + src + ".json")).text()
        : await src.text();
    const data = await request("recipe", JSON.stringify(JSON.parse(text)));
    if (!active()) return;
    const [subject, reference] = await Promise.all([
      sourceKey && request("recall", JSON.stringify({ token: sourceKey })),
      pair && builtInReference(...pair),
    ]);
    if (!active()) return;
    if (!preserveReference && data.steps.some(needsRef)) {
      // Imported JSON may clear an old reference, but cannot invalidate a
      // reference the user explicitly selected while its validation was pending.
      if (refSeq !== templateSeq) return;
      if (!pair) templateSeq++;
      templateAsset = reference;
      showTemplate();
    }
    if (subject) {
      const option = $("samples").querySelector('option[value="' + sourceKey + '"]');
      setSource(subject, option.textContent + ".png");
    }
    steps = data.steps;
    intermediate = false;
    const need = steps.findIndex((s) => s.enabled && needsRef(s));
    select(!pair && need >= 0 ? need : steps.length - 1);
    return true;
  } catch (e) {
    if (!active()) return;
    if (preserveReference) throw e;
    notice("载入失败 · " + (e instanceof SyntaxError ? "JSON 格式错误" : e.message));
  }
}
$("json").onchange = () => {
  if ($("json").files[0]) loadRecipe($("json").files[0]);
  $("json").value = "";
};
$("presets").onchange = () => {
  if ($("presets").value) loadRecipe($("presets").value);
  $("presets").value = "";
};
$("solo").onclick = () => {
  const solo = document.querySelector(".pair").classList.toggle("solo");
  $("solo").textContent = solo ? "双图对照" : "仅结果";
};
// Shared by editors that need the current step input, not the final preview.
async function stepInput(probe = null, signal = undefined, end = selected) {
  if (end === 0 && !probe) return original;
  const prefix = steps.slice(0, end);
  if (probe) prefix.push(probe); // Probe replaces the selected step, even at the 16-step limit.
  return (await request("render", JSON.stringify({
    token, template: templateAsset?.token,
    recipe: {version: 1, steps: prefix},
  }), signal)).image;
}
// Presets only write ordinary recipe parameters; rendering/export never read a preset name.
function kernelPresets(size) {
  const binomial = [1,4,6,4,1];
  const choices = size === 5 ? [
    ["恒等", Array.from({length:25}, (_, i) => Number(i === 12)), 1, 0, "直接截断"],
    ["均值", Array(25).fill(1), 25, 0, "直接截断"],
    ["二项式平滑", binomial.flatMap(r => binomial.map(c => r * c)), 256, 0, "直接截断"],
    ["水平差分（跨四格）", Array.from({length:25}, (_, i) => Number(i === 14) - Number(i === 10)), 1, 0, "零位居中"],
  ] : [
    ["恒等", [0,0,0, 0,1,0, 0,0,0], 1, 0, "直接截断"],
    ["均值", [1,1,1, 1,1,1, 1,1,1], 9, 0, "直接截断"],
    ["高斯近似", [1,2,1, 2,4,2, 1,2,1], 16, 0, "直接截断"],
    ["锐化", [0,-1,0, -1,5,-1, 0,-1,0], 1, 0, "直接截断"],
    ["Sobel X", [-1,0,1, -2,0,2, -1,0,1], 1, 0, "零位居中"],
    ["Sobel Y", [-1,-2,-1, 0,0,0, 1,2,1], 1, 0, "零位居中"],
    ["拉普拉斯", [0,1,0, 1,-4,1, 0,1,0], 1, 0, "零位居中"],
    ["浮雕", [-1,-1,0, -1,0,1, 0,1,1], 1, 128, "直接截断"],
  ];
  const panel = node("details", "");
  const buttons = node("div", "");
  buttons.className = "bar kernel-presets";
  panel.append(node("summary", `快速填入 ${size}×${size} 预设`), buttons,
    node("small", "替换全部权重、除数、偏移和输出映射。保留边界，可继续微调。"));
  for (const [name, weights, divisor, delta, display] of choices) {
    const button = node("button", name);
    button.type = "button";
    button.onclick = () => {
      const patch = { divisor, delta, display };
      weights.forEach((value, index) => {
        const row = 1 + Math.floor(index / size), col = 1 + index % size;
        patch[`w${row}${col}`] = value;
      });
      Object.assign(params, patch);
      for (const [key, value] of Object.entries(patch))
        $("field-" + key).value = value;
      for (const key of ["divisor", "delta"]) $("slider-" + key).value = patch[key];
      schedule();  // One history entry and one preview for the whole edit.
    };
    buttons.append(button);
  }
  return panel;
}
function syncCornerFields() {
  for (const key of ["radius", "iterations", "epsilon"]) {
    const field = $("field-" + key), slider = $("slider-" + key);
    field.disabled = slider.disabled = params.refine !== "亚像素";
    if (field.disabled) field.value = slider.value = params[key];
  }
}
function syncNoiseFields() {
  const gaussian = params.mode === "高斯";
  for (const [key, used] of [["sigma", gaussian], ["percent", !gaussian]]) {
    const field = $("field-" + key), slider = $("slider-" + key);
    field.disabled = slider.disabled = !used;
    if (!used) field.value = slider.value = params[key];
  }
}
function syncPsfFields() {
  const field = $("field-angle"), slider = $("slider-angle");
  field.disabled = slider.disabled = params.mode === "散焦圆盘";
  if (field.disabled) field.value = slider.value = params.angle;
}
function syncPerspectiveFields() {
  const custom = params.canvas === "指定尺寸";
  for (const key of ["out_w", "out_h"]) {
    const field = $("field-" + key), slider = $("slider-" + key);
    field.disabled = slider.disabled = !custom;
    if (!custom) field.value = slider.value = params[key];
  }
}
// Read the calibration report locally. Only the numeric camera model may enter
// the recipe, including the validation request and undo/session history.
function calibrationPanel(spec) {
  const panel = node("fieldset", "");
  panel.id = "calibrationPanel";
  const button = node("button", "导入标定 JSON");
  const file = document.createElement("input");
  Object.assign(file, { id: "calibrationFile", type: "file", accept: ".json,application/json", hidden: true });
  const status = node("small", "");
  status.id = "calibrationStatus";
  status.setAttribute("role", "status");
  const summary = node("div", "");
  summary.id = "calibrationValues";
  panel.append(node("legend", "本步相机参数"), button, file, status, summary,
    node("small", "仅保存尺寸、K 和五个系数。请确认拍摄模式和尺寸与标定一致。"));
  function show() {
    const c = params.calibration;
    const demo = Object.keys(spec.default).every(key => JSON.stringify(c[key]) === JSON.stringify(spec.default[key]));
    summary.replaceChildren(node("strong", (demo ? "合成示例 · " : "配方参数 · ") + c.input_wh.join(" × ") + " px"));
    const k = c.camera_matrix;
    for (const [name, value] of [
      ["fx", k[0][0]], ["fy", k[1][1]], ["cx", k[0][2]], ["cy", k[1][2]],
      ...["k1", "k2", "p1", "p2", "k3"].map((name, i) => [name, c.distortion_k1_k2_p1_p2_k3[i]]),
    ]) {
      const row = node("div", "");
      row.append(node("span", (name === "fx" ? "K · " : name === "k1" ? "D · " : "") + name), node("code", String(value)));
      summary.append(row);
    }
  }
  show();
  button.onclick = () => file.click();
  let serial = 0;
  file.onchange = async () => {
    const src = file.files[0];
    file.value = "";
    if (!src) return;
    const id = ++serial, rev = revision, initial = params.calibration;
    const active = () => panel.isConnected && id === serial && rev === revision;
    status.textContent = "正在检查标定参数…";
    try {
      if (!src.size || src.size > 2 * 1024 ** 2) throw Error("需要非空、最多 2 MiB 的 JSON");
      const bytes = await src.arrayBuffer();
      if (!active()) return;
      const raw = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
      const { version, input_wh, camera_matrix, distortion_k1_k2_p1_p2_k3: d } = raw ?? {};
      const vector = (v, n) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);
      if (version !== 1 || !vector(input_wh, 2) || !input_wh.every(Number.isInteger) ||
          !Array.isArray(camera_matrix) || camera_matrix.length !== 3 ||
          !camera_matrix.every(row => vector(row, 3)) || !vector(d, 5))
        throw Error("需要版本 1、整数尺寸、3×3 相机矩阵及五个有限畸变系数");
      const calibration = { version, input_wh, camera_matrix, distortion_k1_k2_p1_p2_k3: d };
      const step = { ...steps[selected], params: { ...params, calibration } };
      if (recipeTooLarge(steps.map((s, i) => i === selected ? step : s)))
        throw Error("替换后配方过大");
      await request("recipe", JSON.stringify(recipe([step])));
      if (!active()) return;
      params.calibration = calibration;
      show();
      status.textContent = "已载入标定参数";
      schedule();
    } catch (e) {
      if (active()) status.textContent = "未替换，仍使用下方参数 · " +
        (e instanceof SyntaxError ? "JSON 格式错误" : e.message);
    } finally {
      if (panel.isConnected && id === serial && rev !== revision && params.calibration === initial)
        status.textContent = "工作区已变化，请重新导入";
    }
  };
  return panel;
}
function form() {
  const o = current;
  $("drawMarks").hidden = !o.paint;
  if (o.paint)
    $("drawMarks").textContent =
      "在本步输入图上标注 · " + params.marks.length + " 笔";
  $("pickLab").hidden = o.id !== "lab_key";
  $("pickFrequency").hidden = o.id !== "notch_reject";
  $("editGeo").hidden = !o.editor;
  $("editGeo").textContent =
    o.editor === "quad" ? "在本步输入图上选四点" : "在本步输入图上框选";
  $("templateTools").hidden = !o.external;
  $("editLandmarks").hidden = o.id !== "landmark_affine";
  $("atlasRef").hidden = o.id === "external_match" || o.id === "mask_logic";
  $("pickTemplate").textContent =
    o.id === "external_match" ? "上传模板" : "上传参考图";
  if (o.external) showTemplate();
  $("panel").scrollTop = 0;
  $("title").textContent = o.title;
  $("doc").textContent = o.fn + " ↗";
  $("doc").href = o.doc;
  $("doc").title = "打开 OpenCV 官方文档（联网）";
  $("snippet").textContent = o.implementation;
  $("desc").textContent = o.desc;
  $("types").textContent = o.source + " → " + o.out;
  const box = $("params");
  box.replaceChildren();
  if (!o.params.length) box.append(node("p", "此算子无需设置参数。"));
  if (o.id === "landmark_affine") box.append(landmarkEditor.table(o.params));
  let kernelGrid;
  if (["custom_filter", "custom_filter5"].includes(o.id)) {
    const size = o.id === "custom_filter5" ? 5 : 3;
    kernelGrid = node("fieldset", "");
    kernelGrid.className = "kernel-grid";
    kernelGrid.dataset.size = size;
    kernelGrid.append(node("legend", `${size}×${size} 权重 · 中心为锚点`));
    box.append(kernelPresets(size), kernelGrid);
  }
  for (const p of o.params) {
    if (o.id === "landmark_affine" && !p.options) continue;
    if (kernelGrid && /^w[1-5][1-5]$/.test(p.key)) {
      const field = document.createElement("input");
      Object.assign(field, {
        id: "field-" + p.key, type: "number", min: p.min, max: p.max,
        step: p.step, required: true, value: params[p.key], title: p.label,
      });
      field.setAttribute("aria-label", p.label);
      field.oninput = () => {
        if (field.validity.valid) params[p.key] = field.valueAsNumber;
        schedule(selected + "-" + p.key);
      };
      kernelGrid.append(field);
      continue;
    }
    if (p.kind === "calibration") {
      box.append(calibrationPanel(p));
      continue;
    }
    if (p.kind === "strokes") continue;
    const row = node("div", "");
    row.className = "param";
    const label = node("label", p.label);
    label.htmlFor = "field-" + p.key;
    row.append(label, node("span", ""));
    row.lastChild.className = "grow";
    box.append(row);
    const field = document.createElement(p.options ? "select" : "input");
    field.id = label.htmlFor;
    if (p.options) {
      for (const value of p.options) field.add(new Option(value, value));
      field.onchange = () => {
        params[p.key] = field.value;
        if (["psf_blur", "psf_restore"].includes(o.id) && p.key === "mode") syncPsfFields();
        if (o.id === "corners" && p.key === "refine") syncCornerFields();
        if (o.id === "seeded_noise" && p.key === "mode") syncNoiseFields();
        if (o.id === "perspective" && p.key === "canvas") syncPerspectiveFields();
        schedule(selected + "-" + p.key);
      };
      box.append(field);
    } else {
      const slider = document.createElement("input");
      Object.assign(slider, {
        id: "slider-" + p.key,
        type: "range",
        min: p.min,
        max: p.max,
        step: p.step,
        value: params[p.key],
      });
      slider.setAttribute("aria-label", p.label + "滑块");
      Object.assign(field, {
        type: "number",
        min: p.min,
        max: p.max,
        step: p.step,
        required: true,
      });
      const control = Symbol(p.key);
      const update = (key) => {
        if (field.validity.valid) {
          params[p.key] = field.valueAsNumber;
          slider.value = field.value;
        }
        schedule(key);
      };
      field.oninput = () => update(selected + "-" + p.key);
      slider.onpointerdown = (event) => {
        if (event.isPrimary && event.button === 0)
          editGroups.begin(control, event.pointerId);
      };
      slider.oninput = () => {
        field.value = slider.value;
        update(editGroups.key(control, selected + "-" + p.key));
      };
      row.append(field);
      box.append(slider);
    }
    field.value = params[p.key];
    box.append(
      node(
        "small",
        (p.options ? "" : p.min + "–" + p.max + " · ") +
          "默认 " +
          p.default +
          "　" +
          p.hint,
      ),
    );
    if (o.id === "morphology" && p.key === "k")
      setupMorphology(box, o.params.find((item) => item.key === "shape").elements);
  }
  if (o.id === "tone_curve") {
    toneEditor = setupToneCurve(box, params, (key, value) => {
      params[key] = value;
      $("field-" + key).value = $("slider-" + key).value = value;
      schedule(); // Exactly one history entry and backend render per completed drag.
    });
  }
  if (o.id === "corners") syncCornerFields();
  if (o.id === "perspective") syncPerspectiveFields();
  if (o.id === "seeded_noise") syncNoiseFields();
  if (["psf_blur", "psf_restore"].includes(o.id)) syncPsfFields();
}
function invalidateGeometryCsv() {
  const details = $("geometryTable");
  details.hidden = true;
  details.open = false;
  $("geometryColumns").replaceChildren();
  $("geometryRows").replaceChildren();
  $("geometryPage").textContent = "";
  for (const id of ["geometryPrev", "geometryNext"]) {
    $(id).disabled = true;
    $(id).onclick = null;
  }
  const button = $("saveGeometryCsv");
  button.hidden = button.disabled = true;
  button.onclick = null;
}
function renderGeometryTable(report) {
  const details = $("geometryTable");
  const circle = report.op === "circles", ellipse = report.op === "ellipse_fit",
    polar = report.op === "polar_lines", chessboard = report.op === "chessboard_corners";
  const objects = chessboard ? report.corners_xy : circle ? report.circles : ellipse ? report.ellipses : polar ? report.polar_lines : report.segments;
  $("geometryTableTitle").textContent = "查看对象明细 · " + objects.length + " 个" + (polar ? "峰值" : chessboard ? "内角点" : "");
  const description = chessboard
    ? "行/列为 OpenCV 返回列表按指定列数分组的 1 基序号；对称棋盘的方向有歧义，不保证跨图对应同一物理角点。"
    : ellipse
    ? "长短轴是直径。原生绘制参数为浮点；拒绝的拟合仅计数（" + report.rejected_fit_count + "）。"
    : polar ? "ρ 为带符号像素距离，θ 为法线角。列出所有已检查峰值（" + report.examined_count + "），其中 " + report.drawn_count + " 个已绘制；无图内端点的峰值标记为未绘制。端点仅用于画图。"
    : "显示估计坐标和尺寸；实际整数绘制坐标另见导出。";
  $("geometryTableHint").textContent = "与本步 CSV / JSON 对象编号一致。" + description +
    (report.truncated ? " 超出上限的对象仅计数。" : "") +
    (objects.length ? "" : " 没有符合条件的对象明细。");
  const headings = chessboard ? ["编号", "检测行", "检测列", "x · px", "y · px"]
    : circle ? ["编号", "圆心 (x, y) · px", "半径 · px", "直径 · px"]
    : ellipse ? ["编号", "圆心 (x, y) · px", "长轴直径 · px", "短轴直径 · px", "长轴方向 · °", "短长轴比", "轮廓面积 · px²", "轮廓点数"]
    : polar ? ["编号", "ρ · px", "法线 θ · °", "θ · rad", "绘制状态", "图内绘制起点 (x, y) · px", "图内绘制终点 (x, y) · px"]
    : ["编号", "起点 (x, y) · px", "终点 (x, y) · px", "长度 · px", "方向 · °"];
  for (const label of headings) {
    const th = node("th", label);
    th.scope = "col";
    $("geometryColumns").append(th);
  }
  const pair = xy => xy.join(", ");
  const size = 12;
  let page = 0;
  const previous = $("geometryPrev"), next = $("geometryNext");
  const pages = Math.max(1, Math.ceil(objects.length / size));
  const showPage = () => {
    if (details.hidden) return;
    const start = page * size, end = Math.min(start + size, objects.length);
    const fragment = document.createDocumentFragment();
    for (let i = start; i < end; i++) {
      const obj = objects[i];
      const values = chessboard ? [Math.floor(i / report.pattern_inner_cols_rows[0]) + 1, i % report.pattern_inner_cols_rows[0] + 1, ...obj]
        : circle ? [pair(obj.center_xy), obj.radius_px, obj.diameter_px]
        : ellipse ? [pair(obj.center_xy), obj.major_diameter_px, obj.minor_diameter_px,
          obj.major_orientation_deg ?? "未定义", obj.minor_major_ratio, obj.contour_area_px2, obj.contour_points]
        : polar ? [obj.rho_px, obj.normal_angle_deg, obj.normal_angle_rad,
          obj.drawn_start_xy === null ? "未绘制" : "已绘制",
          obj.drawn_start_xy === null ? "—" : pair(obj.drawn_start_xy),
          obj.drawn_end_xy === null ? "—" : pair(obj.drawn_end_xy)]
        : [pair(obj.start_xy), pair(obj.end_xy), obj.length_px, obj.orientation_deg ?? "未定义"];
      const row = node("tr", "");
      const index = node("th", String(i + 1));
      index.scope = "row";
      row.append(index);
      for (const value of values) row.append(node("td", String(value)));
      fragment.append(row);
    }
    $("geometryRows").replaceChildren(fragment);
    $("geometryPage").textContent = objects.length ?
      (start + 1) + "–" + end + " / " + objects.length + " · " + (page + 1) + "/" + pages + " 页" :
      "0 / 0";
    // Keep keyboard focus on a usable pager when reaching either boundary.
    const active = document.activeElement;
    previous.disabled = page === 0;
    next.disabled = page + 1 >= pages;
    if (active === previous && previous.disabled && !next.disabled) next.focus();
    if (active === next && next.disabled && !previous.disabled) previous.focus();
  };
  previous.onclick = () => { if (page > 0) { page--; showPage(); } };
  next.onclick = () => { if (page + 1 < pages) { page++; showPage(); } };
  details.hidden = false;
  showPage();
}
function measurements(data) {
  invalidateGeometryCsv();
  const d = data.details[selected]?.report;
  if (!d) {
    $("metrics").hidden = true;
    return;
  }
  $("metrics").hidden = false;
  $("metrics").classList.remove("stale");
  $("saveReport").disabled = false;
  const grid = $("metricGrid");
  grid.replaceChildren();
  const add = (name, value) => {
    const cell = node("div", "");
    cell.append(node("strong", value), node("small", name));
    grid.append(cell);
  };
  const pct = (x) => (100 * x).toFixed(1) + "%";
  const addAffineOverlap = () => {
    if (d.valid_pixels === undefined) return;
    add("参考图覆盖 · 有效像素", pct(d.coverage) + " · " + d.valid_pixels);
    add("有效区灰度 RMSE / PSNR", !d.valid_pixels ? "无有效重叠" :
      d.rmse_gray.toFixed(2) + " / " + (d.psnr_gray_db === null ? "∞" : d.psnr_gray_db.toFixed(2) + " dB"));
  };
  $("metricTitle").textContent = d.method
    ? d.method + " · " + d.norm
    : "本步关键点";
  $("transform").hidden = !d.matrix;
  if (d.op === "measure") {
    $("metricTitle").textContent = "轮廓几何测量 · 外轮廓";
    add("已标注 / 检出", d.contours.length + " / " + d.external_count);
    const first = d.contours[0];
    if (first) {
      add("最大轮廓面积 · px²", first.area_px2.toFixed(1));
      add("闭合周长 · px", first.perimeter_px.toFixed(1));
      add("最小包围圆半径 · px", first.enclosing_radius_px.toFixed(1));
    }
    $("metricNote").textContent = first
      ? "几何面积不等于前景像素数，孔洞不扣除。JSON 含每个标注轮廓的边框、质心、包围圆、圆度和凸实度。"
      : "没有符合最小面积的非零面积外轮廓。";
  } else if (["template", "external_match"].includes(d.op)) {
    const scope = {including_source: "含原模板自身", nonoverlap: "仅非重叠位置", external: "外部模板"}[d.search_scope];
    $("metricTitle").textContent = "模板匹配 · " + scope;
    add(d.op === "external_match" ? "最佳匹配分数" : "最高相关系数", d.best_score.toFixed(4));
    if (d.op === "external_match") add("最佳位置的原始值", d.raw_score.toFixed(4));
    add("最佳左上角 (x, y)", d.best_xy.join(", "));
    add("模板宽 × 高 · px", d.template_size.join(" × "));
    add("得分图宽 × 高 · px", d.score_map_size.join(" × "));
    add("参与比较的候选数", d.candidate_count);
    if (d.op === "external_match") add("最低匹配分数 " + d.params.minimum, d.threshold_passed ? "达标" : "未达标");
    $("metricNote").textContent = d.method + (d.method === "TM_SQDIFF_NORMED" ? "：分数 = 1 − 原始距离。" : "：分数 = 原始相关值。") + "分数越高越相似，不是概率。热图每个像素对应一个候选左上角。";
  } else if (d.op === "tone_curve") {
    $("metricTitle").textContent = "色调映射 · " + d.channel_mapping;
    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 128;
    canvas.style.cssText = "width:100%;max-width:256px;height:auto;background:#172132";
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "输入→输出：" + d.input_knots.map((x,i) => x + "→" + d.output_knots[i]).join("，"));
    const ctx = canvas.getContext("2d");
    ctx.strokeStyle = "#728092";
    ctx.beginPath(); ctx.moveTo(0,127); ctx.lineTo(255,0); ctx.stroke();
    ctx.strokeStyle = "#69efd7"; ctx.lineWidth = 2;
    ctx.beginPath();
    d.lut.forEach((y,x) => x ? ctx.lineTo(x,127-y*127/255) : ctx.moveTo(0,127-y*127/255));
    ctx.stroke();
    grid.append(canvas);
    add("控制点输出", d.output_knots.join(" / "));
    $("metricNote").textContent = "横轴：输入 0–255；纵轴：输出 0–255（向上增大）。青线为实际 256 项查找表，灰线为恒等。JSON 包含全部映射值。";
  } else if (d.op === "otsu" || d.op === "triangle") {
    $("metricTitle").textContent = "自动阈值 · " + (d.op === "otsu" ? "Otsu" : "Triangle");
    add("OpenCV 返回阈值", d.threshold);
    add("白色前景条件", "灰度 " + (d.foreground_rule === ">" ? ">" : "≤") + " " + d.threshold);
    add("前景 / 总像素", d.foreground_pixels + " / " + d.total_pixels);
    add("前景占比", (d.foreground_fraction * 100).toFixed(2) + "%");
    $("metricNote").textContent = "按本步输入的灰度计算。反转前景只改变判定方向，不改变阈值；全黑或全白也可能是有效结果。";
  } else if (d.op === "distance_map") {
    const label = d.params.metric === "L2" ? "L2 · 5×5 近似" : d.params.metric;
    $("metricTitle").textContent = "距离变换 · " + label;
    add("前景 / 背景像素", d.foreground_pixels + " / " + d.background_pixels);
    add("前景最大距离 · px", d.max_distance_px?.toFixed(3) ?? "无");
    add("前景平均距离 · px", d.mean_distance_px?.toFixed(3) ?? "无");
    add("首个峰值 (x, y)", d.peak_xy?.join(", ") ?? "无");
    $("metricNote").textContent = d.foreground_pixels
      ? "距离只量到图内背景。灰度预览按本图拉伸，不能跨图比较亮度；并列峰值取从上到下、从左到右遇到的第一个。"
      : "图内没有前景，因而没有可统计的距离。请降低灰度阈值或换图。";
  } else if (d.op === "rotate") {
    $("metricTitle").textContent = "中心旋转 · 源 → 目标矩阵";
    add("旋转中心 (x, y) · px", d.center_xy.join(", "));
    add("输出尺寸 · px", d.output_wh.join(" × "));
    add("插值", d.interpolation);
    add("超界", d.border_type);
    add("矩阵第 1 行", d.source_to_output_2x3[0].map(x => x.toFixed(5)).join("   "));
    add("矩阵第 2 行", d.source_to_output_2x3[1].map(x => x.toFixed(5)).join("   "));
    $("metricNote").textContent = "像素中心 0 基坐标，x 向右、y 向下。矩阵将源坐标映射到目标坐标；warpAffine 内部反向采样。保持原画布尺寸，精确矩阵见数据 JSON；标签/二值掩模推荐最近邻。";
  } else if (d.op === "rotated_crop") {
    $("metricTitle").textContent = "前景旋转框 · " + d.params.scope;
    add("原图 → 裁切", d.input_wh.join("×") + " → " + d.output_wh.join("×"));
    add("连通块 / 拟合像素", d.components + " / " + d.selected_pixels);
    add("输入长边角度", d.angle_deg_image_xy.toFixed(2) + "°");
    $("metricNote").textContent = "长边转水平；不判断物体头尾，可能相差 180°。近方形长宽易互换约 90°。JSON 含四角（对应输出左上起顺时针）及原图到输出的仿射矩阵。";
  } else if (d.op === "guo_hall") {
    $("metricTitle").textContent = "拓扑细化 · " + (d.converged ? "已收敛" : "未确认收敛");
    add("实际轮数 / 有效上限", d.iterations + " / " + d.effective_limit);
    add("原前景 / 剩余像素", d.input_pixels + " / " + d.retained_pixels);
    $("metricNote").textContent = {stable: "整轮无删除，已确认收敛。", iteration_limit: "达到所选轮数，最后一轮仍有删除。", work_budget: "达到像素工作预算，最后一轮仍有删除。"}[d.stop_reason];
  } else if (d.op === "contour_tree") {
    $("metricTitle").textContent = "孔洞与嵌套轮廓 · 轮廓树";
    add("前景连通块（含岛）", d.foreground_components);
    add("孔洞", d.holes);
    add("欧拉数 · 块 − 孔", d.euler);
    add("最深层（最外为 0）", d.max_depth ?? "无");
    $("metricNote").textContent = "青线：8 连通前景；橙线：4 连通封闭背景。连到图边的不算孔。JSON 列出 " + d.records.length + " / " + d.contour_count + " 条边界的父层级与几何面积（非像素数）。";
  } else if (d.op === "flood") {
    $("metricTitle").textContent = "种子漫水填充 · " + d.range_mode;
    add("种子 (x, y) · px", d.seed_xy.join(", "));
    add("种子像素 · " + (d.seed_channels === "gray" ? "灰度" : "BGR"), d.seed_values.join(" / "));
    add("连通性 / 对称容差", d.connectivity + " / " + d.params.diff);
    add("填充像素", d.filled_pixels + " · " + pct(d.filled_fraction));
    add("包围框 (x, y, w, h) · px", d.bbox_xywh.join(", "));
    $("metricNote").textContent = (d.range_mode === "固定范围" ? "与种子像素逐通道比较。" : "与已连通邻点逐通道比较，可能沿渐变扩散。") + " 白色为填充区域，面积为原生像素计数，不代表语义分割置信度。";
  } else if (d.op === "components") {
    $("metricTitle").textContent = "连通域测量 · " + d.params.connect + " 连通";
    add("保留区域", d.retained_count);
    add("保留 / 前景像素", d.retained_pixels + " / " + d.foreground_pixels);
    const first = d.components[0];
    if (first) {
      add("最大区域 · 像素", first.pixels);
      add("最大区域质心 (x, y)", first.centroid_xy.map(x => x.toFixed(2)).join(", "));
    }
    $("metricNote").textContent = d.retained_count === 0 ? "没有符合最小面积的前景区域。" :
      "报告列出 " + d.components.length + " / " + d.retained_count + " 个区域" +
      (d.truncated ? "（仅保留面积最大的 " + d.detail_limit + " 个明细）" : "") +
      "，含边框、质心及 BGR 颜色；总数和面积统计不截断。";
  } else if (d.op === "phase_shift") {
    $("metricTitle").textContent = "相位相关 · 输入 → 参考";
    add("水平 px", d.dx.toFixed(3));
    add("垂直 px", d.dy.toFixed(3));
    add("峰响应", d.response.toFixed(4));
    $("metricNote").textContent = "右、下为正。峰响应衡量相关峰集中度，不能作为匹配概率。";
  } else if (d.op === "landmark_affine") {
    $("metricTitle").textContent = "三对点仿射 · 输入 → 参考";
    add("输入 → 输出", d.input_size.join("×") + " → " + d.reference_size.join("×"));
    add("控制点 RMSE · px", d.rmse_px.toPrecision(3));
    add("镜像翻转", d.mirrored ? "是" : "否");
    addAffineOverlap();
    $("matrix").textContent = d.matrix.map(row => row.map(x => x.toPrecision(6)).join("  ")).join("\n");
    $("metricNote").textContent = "左上像素中心为 (0, 0)，右、下为正。三对点恰好确定仿射矩阵，残差接近零也可能选错点。请用其他位置检查对齐。";
  } else if (d.op === "ecc_align") {
    $("metricTitle").textContent = "ECC 强度配准 · " + d.params.motion;
    add("ECC 相关系数", d.ecc.toFixed(6));
    add("迭代上限 / ε", d.params.iterations + " / " + d.epsilon.toExponential());
    add("迭代高斯核", d.params.gauss + " × " + d.params.gauss);
    addAffineOverlap();
    $("matrix").textContent = d.matrix.map(row => row.map(x => x.toPrecision(6)).join("  ")).join("\n");
    $("metricNote").textContent = "矩阵将输入像素坐标映到参考坐标，向右、向下为正。系数衡量灰度相关，不是正确配准的概率；达到迭代上限也会返回估计。";
  } else if (d.mask_pixels !== undefined) {
    $("metricTitle").textContent =
      d.op === "retouch" ? "待修补区域" : "掩码统计";
    add("选中像素", d.mask_pixels);
    add("面积占比", pct(d.fraction));
    add(
      "质心 x, y · px",
      d.centroid ? d.centroid.map((v) => v.toFixed(1)).join(", ") : "—",
    );
    add("外接框填充率", d.bbox_fill == null ? "—" : pct(d.bbox_fill));
    if (d.touching_edges.length) {
      const names = { left: "左", top: "上", right: "右", bottom: "下" };
      add("触及输入图边界", d.touching_edges.map((edge) => names[edge]).join("、"));
    }
    if (d.equalization) {
      const e = d.equalization;
      $("metricTitle").textContent = "选区均衡 · " + e.plane;
      add("均衡前范围", e.before?.join("–") ?? "—");
      add("均衡后范围", e.after?.join("–") ?? "—");
      add("实际变化像素", e.changed);
    }
    $("metricNote").textContent = d.bbox
      ? "外接框 x, y, w, h · " +
        d.bbox.join(", ") +
        " · " +
        d.channels +
        " 均值 " +
        d.mean.map((n) => n.toFixed(1)).join(" / ")
      : "空掩码，请检查标注、反选和边界调整。";
    $("saveMask").hidden = !data.mask;
    $("saveMask").onclick = data.mask
      ? () => download("mask.png", data.mask.url)
      : null;
  } else if (d.op === "pair_hist") {
    $("metricTitle").textContent = d.params.space + " · 全图分布";
    add("交集 · 越高越近", pct(d.intersection));
    add("巴氏距离 · 越低越近", d.bhattacharyya.toFixed(4));
    $("metricNote").textContent =
      (d.params.view === "保留输入"
        ? "本步保留输入像素。"
        : "同一分箱内的像素同亮。") +
      "两项指标均忽略位置，颜色相近的不同物体也可能得分相似。";
  } else if (d.op === "pair_diff") {
    $("metricTitle").textContent = "全图差异 · " + d.params.space;
    const fmt = (x) => Number(x.toPrecision(5)).toString();
    add("平均绝对误差 MAE", fmt(d.mae));
    add("均方误差 MSE", fmt(d.mse));
    add("均方根误差 RMSE", fmt(d.rmse));
    add("峰值信噪比 PSNR", d.psnr_db === null ? "∞（所选通道完全一致）" : fmt(d.psnr_db) + " dB");
    if (d.params.space !== "灰度") add("灰度 MAE（对照）", fmt(d.mae_gray));
    add("最大灰度差", d.max_gray);
    $("metricNote").textContent =
      (d.params.space === "灰度" ? "先各自转为灰度，再按像素比较。" : "B、G、R 三个通道等权统计。") +
      " MAE 和 RMSE 单位为灰阶或通道强度，MSE 为其平方。PSNR 按峰值 255 计算；完全一致时 JSON 记为 null。显示增益不影响数值。";
  } else if (d.op === "psf_blur") {
    $("metricTitle").textContent = "离散点扩散函数 · " + d.params.mode;
    add("有效像素", d.support_pixels);
    add("每个有效像素的权重", "1 / " + d.support_pixels);
    add("边界", d.border_type);
    const details = node("details", "");
    const pre = node("pre", d.support_rows.map(row => row.replaceAll("0", "·").replaceAll("1", "■")).join("\n"));
    details.append(node("summary", "查看实际核 · ■ 参与平均"), pre);
    $("metricNote").replaceChildren(details);
  } else if (d.op === "polar_lines") {
    $("metricTitle").textContent = "标准霍夫直线 · ρ / θ";
    add("检出 / 检查 / 已绘制", d.detected_count + " / " + d.examined_count + " / " + d.drawn_count);
    add("查看峰值上限", d.detail_limit);
    const first = d.polar_lines[0];
    if (first) {
      add("首条 ρ · px", first.rho_px.toFixed(3));
      add("首条法线 θ · °", first.normal_angle_deg.toFixed(3));
    }
    $("metricNote").textContent = (first ? "" : "没有符合当前参数的直线。") + (d.truncated ? "已达到检查上限，其余峰值仅计数。" : "") +
      " x cosθ + y sinθ = ρ，θ 是法线角而非线段方向。原点为本步输入图左上像素中心，x 向右、y 向下。JSON / 本步 CSV 记录极坐标和实际图内绘制端点；量化后不与图内相交的峰值不绘制。不是实际线段长度，也不是置信度。";
  } else if (d.op === "lines" || d.op === "lsd") {
    const lsd = d.op === "lsd";
    $("metricTitle").textContent = (lsd ? "LSD 亚像素线段" : "概率霍夫线段") + " · 像素测量";
    add("检出 / 保留 / 已标注", d.detected_count + " / " + d.retained_count + " / " + d.drawn_count);
    if (lsd) add("长度过滤", d.filtered_count);
    add("绘制上限", d.detail_limit);
    const first = d.segments[0];
    const orientation = rec => rec.orientation_deg === null ? "未定义" : (Number(rec.orientation_deg.toFixed(2)) % 180).toFixed(2) + "°";
    if (first) {
      add("首条长度 · px", first.length_px.toFixed(2));
      add("首条方向", orientation(first));
    }
    const note = (lsd ? "较长线段优先；按原始端点长度过滤。" : "按 OpenCV 返回顺序保留；已应用检测器参数。") +
      (d.truncated ? "已达到绘制上限，其余仅计数。" : "") +
      " 本步输入图左上像素中心为 (0,0)，x 向右，y 向下；方向从正 x 轴顺时针，按 180° 取模。JSON / 本步 CSV 含全部已绘制线段的原始及绘制端点；不是置信度或校准尺寸。";
    $("metricNote").textContent = (first ? "" : "没有符合当前参数的线段。") + note;
  } else if (d.op === "ellipse_fit") {
    $("metricTitle").textContent = "椭圆拟合 · 像素测量";
    add("轮廓 / 合格 / 已绘制", d.contour_count + " / " + d.eligible_count + " / " + d.drawn_count);
    add("已尝试 / 拒绝拟合", d.examined_count + " / " + d.rejected_fit_count);
    const first = d.ellipses[0];
    if (first) {
      add("首个长轴 / 短轴 · px", first.major_diameter_px.toFixed(2) + " / " + first.minor_diameter_px.toFixed(2));
      add("首个长轴方向 · °", first.major_orientation_deg === null ? "未定义" : (Number(first.major_orientation_deg.toFixed(2)) % 180).toFixed(2));
      add("首个圆心 (x, y) · px", first.center_xy.map(v => v.toFixed(2)).join(", "));
    }
    $("metricNote").textContent = (first ? "" : "没有符合当前参数且有效的拟合。") +
      (d.truncated ? "已达到拟合尝试上限，其余合格轮廓仅计数。" : "") +
      "亮区及孔洞轮廓按面积从大到小尝试，忽略少于五点的轮廓。长短轴为直径，长轴角从正 x 轴顺时针模 180°（近圆方向不稳定）；JSON / 本步 CSV 保留原生绘制参数。这些是图像像素估计，不是置信度或校准尺寸。";
  } else if (d.op === "circles") {
    $("metricTitle").textContent = "霍夫圆检测 · 像素测量";
    add("检出 / 已标注", d.detected_count + " / " + d.drawn_count);
    const first = d.circles[0];
    if (first) {
      add("首个圆心 (x, y) · px", first.center_xy.map(v => v.toFixed(3)).join(", "));
      add("首个半径 · px", first.radius_px.toFixed(3));
      add("首个直径 · px", first.diameter_px.toFixed(3));
    }
    $("metricNote").textContent = first
      ? "本步输入图左上像素中心为 (0,0)，x 向右、y 向下。绘制 OpenCV 返回的前 " + d.drawn_count + " 个圆" +
        (d.truncated ? "（上限 " + d.detail_limit + "，其余仅计数）" : "") +
        "，报告按 y、x、半径升序排列。JSON / 本步 CSV 保留估计坐标和整数绘制坐标；不是置信度或校准尺寸。"
      : "未检出符合当前参数的圆。尝试调整半径范围或降低圆心累加阈值。";
  } else if (d.op === "corners") {
    $("metricTitle").textContent = "Shi-Tomasi · " + (d.params.refine || "整像素");
    add("检出 / 采用亚像素结果", d.corner_count + " / " + d.subpixel_count);
    add("最大定位移动 (px)", d.max_shift_px === null ? "无角点" : d.max_shift_px.toFixed(3));
    const first = d.corners[0];
    if (first) add("首个角点 (x, y)", first.final_xy.map(v => v.toFixed(3)).join(", "));
    $("metricNote").textContent = "JSON 给出检测顺序前 100 个角点的原始与输出坐标（输入图像素，左上为原点）。窗口越界或图像太小时保留原坐标。位移不是定位误差。";
  } else if (d.op === "chessboard_corners") {
    $("metricTitle").textContent = "棋盘格 · 完整内角点";
    add("指定列 × 行", d.pattern_inner_cols_rows.join(" × "));
    add("检出 / 预期", d.detected_corners + " / " + d.expected_corners);
    add("完整棋盘格", d.found ? "检出" : "未检出");
    add("细化", ({native:"原生",subpixel:"亚像素",skipped_boundary:"靠近边界，保留原生",skipped_invalid:"细化无效，保留原生",not_available:"不可用"})[d.refinement]);
    $("metricNote").textContent = d.found ? "OpenCV 返回逐行的内角点坐标；对称棋盘的方向有歧义，不保证跨图总以同一物理角点为起点。PNG 连线供检查，JSON 保存浮点像素坐标。不是标定精度。" : (d.status === "image_too_small" ? "图像短边小于 16 px，无法搜索。" : "未得到完整的指定棋盘格；请检查内角点行列数、棋盘边界及光照。不会把部分检测点当成标定点。");
  } else if (d.op === "calibrated_lens") {
    $("metricTitle").textContent = "标定校正 · 完整 K/D";
    add("标定尺寸 · px", d.input_wh.join(" × "));
    add("采样中心位于原图范围", pct(d.sample_center_fraction));
    add("超界填充", d.border);
    add("插值", d.interpolation);
    $("metricNote").textContent = (d.distortion_k1_k2_p1_p2_k3.every(v => v === 0)
      ? "五项畸变均为零，像素原样复制。" : "输出沿用输入内参 K。") +
      "图内采样比例不代表标定精度。完整 K 和 D 见参数面板及数据 JSON。";
  } else if (d.op === "lens_correct") {
    $("metricTitle").textContent = "镜头校正 · 假定内参";
    add("fx = fy · px", d.camera_matrix[0][0].toFixed(2));
    add("主点 (cx, cy) · px", d.camera_matrix[0][2].toFixed(2) + ", " + d.camera_matrix[1][2].toFixed(2));
    add("k1 / k2 / p1 / p2", d.distortion_k1_k2_p1_p2_k3.slice(0,4).join(" / "));
    add("采样中心位于原图范围", pct(d.sample_center_fraction));
    $("metricNote").textContent = "假定方形像素、主点居中并使用相同输出内参 K。以上是手动指定模型，不是标定结果。落在原图像素中心范围的比例不是几何校正精度，也不保证每个插值邻点都在图内。JSON 包含完整 K 和 OpenCV 顺序 D=[k1,k2,p1,p2,k3]。";
  } else if (d.op === "lbp_compare") {
    $("metricTitle").textContent = "双图 LBP · 归一化纹理直方图";
    add("区域网格 · 每格箱数", d.region_grid_wh.join(" × ") + " · " + d.bins_per_region);
    add("每图描述子长度", d.descriptor_length);
    add("L1 距离", d.l1_distance.toFixed(6));
    add("对称 χ² 距离", d.chi_square_symmetric.toFixed(6));
    add("Hellinger 距离", d.hellinger_distance.toFixed(6));
    add("直方图交集", d.histogram_intersection.toFixed(6));
    add("编码不一致像素", d.mismatch_pixels + " · " + pct(d.mismatch_fraction));
    $("metricNote").textContent = "白色像素表示同位置编码不同，不是直方图距离热图。各区域归一化并等权拼接；L1 为 0–2，χ² 为 0–1，Hellinger 为 0–1（越小越近），交集为 0–1（越大越近）。循环均匀编码仅对位串循环移位不变，不保证任意图像旋转、尺度或视角不变。";
  } else if (d.op === "hog_compare") {
    $("metricTitle").textContent = "双图 HOG · 原生 L2-Hys 描述子";
    add("有效尺寸 · px", d.used_wh.join(" × "));
    add("裁去右 / 下 · px", d.discarded_right_bottom.join(" / "));
    add("每图描述子长度", d.descriptor_length);
    add("余弦相似度", d.cosine_similarity === null ? "未定义（零向量）" : d.cosine_similarity.toFixed(6));
    add("L2 距离", d.l2_distance.toFixed(6));
    $("metricNote").textContent = "预览是共同裁切区域的灰度绝对差，不是 HOG 响应或热图。描述子由重叠块 L2-Hys 归一化；任意零向量的余弦未定义。需要相同尺寸、位置与参数，不估计配准或物体相同概率；L2 距离不可跨描述子长度直接比较。";
  } else if (d.op === "hog_cells") {
    $("metricTitle").textContent = "HOG 方向直方图 · 原生梯度投票";
    add("单元格网格 / 非整格", d.cell_grid_wh.join(" × ") + " / " + d.partial_cells);
    add("非零单元格", d.active_cells);
    add("原始直方图元素数", d.raw_histogram_length);
    add("总梯度投票", d.total_gradient_vote.toFixed(1));
    $("metricNote").textContent = "方向为梯度（非边缘切线）：向右 0°，向下 90°，正反同向。亮度与线长随格内平均投票相对全图最大值变化，无法直接跨图比较。不补齐、不作分块归一化；JSON 提供全图分方向票数，并非完整 HOG 描述子。";
  } else if (d.op === "nearest_seed") {
    $("metricTitle").textContent = "最近像素传播 · 参考掩码";
    add("已知种子像素", d.known_pixels + " · " + pct(d.known_fraction));
    add("传播 / 实际改变像素", d.propagated_pixels + " / " + d.changed_pixels);
    add("未知区平均近似距离 · px", d.mean_propagated_approx_distance_px.toFixed(2));
    add("最大近似距离 · px", d.max_approx_distance_px.toFixed(2));
    $("metricNote").textContent = "每个已知像素单独编号，按 OpenCV 的 5×5 近似欧氏距离选最近种子，等距时使用原生标签选择。保留种子源像素，其他位置直接复制颜色；不估计真实物体边界，也不是内容感知修复。";
  } else if (d.op === "detail_enhance") {
    $("metricTitle").textContent = "保边细节 · 原生增强";
    add("原始 / 输出通道", d.input_channels + " / " + d.output_channels);
    add("尺寸 · px", d.input_wh.join(" × "));
    add("改变的像素", d.changed_pixels);
    add("平均 / 最大绝对通道差", d.mean_abs_channel_delta.toFixed(2) + " / " + d.max_abs_channel_delta);
    add("全图灰度标准差 · 前 / 后", d.gray_std_before.toFixed(2) + " / " + d.gray_std_after.toFixed(2));
    $("metricNote").textContent = "改变像素按任一 BGR 通道变化计数；灰度输入先扩为 BGR。灰度标准差只是整体对比度统计，不代表细节真实性或检索精度。原生增强也可能放大噪声或改变颜色。";
  } else if (d.op === "morph_prominence") {
    $("metricTitle").textContent = "形态学峰谷 · " + d.params.mode;
    add("高度 h · 灰度级", d.height_gray);
    add("迭代 / 实际上限", d.performed_iterations + " / " + d.effective_limit);
    add("状态", d.converged ? "已收敛" : "未确认收敛");
    add("非零 / 等于 h 的像素", d.nonzero_pixels + " / " + d.full_height_pixels);
    add("最大 / 平均残差", d.max_residual + " / " + d.mean_residual.toFixed(2));
    $("metricNote").textContent = (d.converged ? "已确认重建不动点。" : "尚未确认不动点：当前残差是有限次传播的上界，可能高估峰谷。") + " 输出真实灰度级 0–h，不拉伸。平坦的全图也可能整图等于 h；像素数不是峰或物体数。";
  } else if (d.op === "morph_reconstruct") {
    $("metricTitle").textContent = "形态学重建 · " + d.params.mode;
    add("迭代 / 实际上限", d.performed_iterations + " / " + d.effective_limit);
    add("状态", d.converged ? "已收敛" : "未确认收敛");
    add("末次改变像素", d.last_changed_pixels);
    add("相对原灰度改变像素", d.changed_pixels);
    $("metricNote").textContent = d.converged ? "已执行一次传播且确认结果无改变，达到重建不动点。" : (d.stop_reason === "work_limit" ? "达到总工作量上限。" : "达到指定迭代上限。") + " 尚未确认不动点：当前预览只是有限次传播结果，可缩小图像或增加迭代次数。";
  } else if (d.op === "local_normalize") {
    $("metricTitle").textContent = "局部标准化 · 有符号灰度响应";
    add("局部标准差 min / max", d.sigma_min.toFixed(2) + " / " + d.sigma_max.toFixed(2));
    add("使用标准差下限", d.floored_pixels + " · " + pct(d.floored_fraction));
    add("显示前超出 0–255", d.clipped_pixels + " · " + pct(d.clipped_fraction));
    $("metricNote").textContent = "每像素窗口使用反射边界，局部总体标准差（灰度级）。128 为局部零残差；比邻域均值亮/暗分别对应高/低响应。平坦区的噪声仍可能放大，增加标准差下限可抑制。超界比例是显示截断统计，不是匹配或分割置信度。";
  } else if (d.op === "dct_restore") {
    $("metricTitle").textContent = "分块 DCT 重建 · 8×8";
    add("复制补齐宽 × 高 · px", d.padded_wh.join(" × "));
    add("保留槽 / 全部槽", d.retained_coefficients + " / " + d.total_coefficients);
    add("保留的能量", d.retained_energy_fraction === null ? "无能量" : pct(d.retained_energy_fraction));
    add("MAE / PSNR · 裁回原图", d.mae.toFixed(2) + " / " + (d.psnr_db === null ? "∞" : d.psnr_db.toFixed(2) + " dB"));
    const chart = node("div", "");
    const canvas = document.createElement("canvas");
    canvas.id = "dctEnergyGrid";
    canvas.width = canvas.height = 196;
    canvas.style.cssText = "width:100%;max-width:196px;height:auto;background:#172132";
    canvas.setAttribute("role", "img");
    const range = d.params.keep_x + "×" + d.params.keep_y;
    canvas.setAttribute("aria-label", "DCT 能量矩阵，横轴 u、纵轴 v，保留 " + range + " 个频率位置" + (d.retained_energy_fraction === null ? "；无能量" : ""));
    const ctx = canvas.getContext("2d");
    const ox = 26, oy = 18, cell = 20;
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#e5edf7";
    ctx.fillText("u →", 2, 11);
    ctx.fillText("v ↓", 2, 192);
    d.coefficient_energy_fraction_yx.forEach((row, y) => {
      row.forEach((f, x) => {
        // Fixed logarithmic color scaling relative to all coefficient energy,
        // not to the selected rectangle. Tiny but real AC energy stays visible.
        const t = Math.log1p(1000 * f) / Math.log1p(1000);
        ctx.fillStyle = "rgb(" + Math.round(22 + 225*t) + "," + Math.round(31 + 120*t) + "," + Math.round(45 + 20*t) + ")";
        ctx.fillRect(ox+x*cell, oy+y*cell, cell-1, cell-1);
      });
      ctx.fillStyle = "#e5edf7";
      ctx.fillText(String(y), ox-12, oy+y*cell+13);
      ctx.fillText(String(y), ox+y*cell+6, oy-4);
    });
    ctx.strokeStyle = "#69efd7";
    ctx.lineWidth = 2;
    ctx.strokeRect(ox-1, oy-1, d.params.keep_x*cell, d.params.keep_y*cell);
    chart.append(canvas, node("small", "原始能量（对数色阶） · 青框保留 " + range + (d.retained_energy_fraction === null ? " · 无能量" : "")));
    grid.append(chart);
    $("metricNote").textContent = "能量格按频率位置汇总全部块、全部通道及补边。左上为 DC；横轴 u、纵轴 v（0–7），亮色越强，青框仅表示保留范围；黑图全部格为零。JSON 含 8×8 原始能量占比矩阵。系数槽不等于文件压缩率，MAE/PSNR 使用裁回后的实际8位图；不是 JPEG。";
  } else if (d.op === "zero_crossing") {
    $("metricTitle").textContent = "LoG · 带符号拉普拉斯";
    add("边缘像素", d.edge_pixels);
    add("正 / 负响应像素", d.positive_pixels + " / " + d.negative_pixels);
    add("最大绝对响应", d.max_abs_response.toFixed(2));
    $("metricNote").textContent = "检测正负响应交界，近零响应归零；平坦区与宽零值平台不算交叉。每个相邻异号对标记较接近零的一侧，单个零值也可位于异号点之间。";
  } else if (d.op === "contour_line") {
    $("metricTitle").textContent = "最大前景块 · 轮廓直线拟合";
    add("前景块数 / 最大块像素", d.component_count + " / " + d.selected_pixels);
    add("采样点 / 外轮廓点", d.used_points + " / " + d.contour_points);
    if (d.status === "ok") {
      add("方向角 · x 向右、y 向下", d.angle_deg.toFixed(2) + "°");
      add("平均垂距 · 已采样点", d.mean_abs_distance_px.toFixed(2) + " px");
    }
    $("metricNote").textContent = ({empty:"未选中前景，请调整阈值或极性。",all_foreground:"全图均为前景，无法区分目标。",insufficient_points:"至少需要两个不同轮廓点。",invalid_fit:"无法得到有限的拟合方向。",ok:"线段端点只是画布裁剪位置。垂距越小表示这些采样点越贴线，不是置信度；近圆物体的方向不宜解释。"})[d.status];
  } else if (d.op === "mser_regions") {
    $("metricTitle").textContent = "MSER · 稳定区域";
    add("检出 / 显示", d.region_count + " / " + d.shown);
    add("输入 → 分析图", d.input_wh.join("×") + " → " + d.analysis_wh.join("×"));
    if (d.shown) add("最大区域像素", d.regions[0].pixels);
    $("metricNote").textContent = "区域可嵌套，同一外框可对应不同区域。框与面积均以分析图为准；这里不识别文字或物体。";
  } else if (d.op === "guided_smooth") {
    $("metricTitle").textContent = "灰度引导 · 局部线性平滑";
    add("窗口 (px)", d.window.join(" × "));
    add("归一化正则项 ε", d.epsilon_normalized);
    add("边界延拓", d.border_type);
    $("metricNote").textContent = "同一灰度引导图用于各通道。半径为 0 时保留原图。";
  } else if (["custom_filter", "custom_filter5"].includes(d.op)) {
    $("metricTitle").textContent = `${d.kernel.length}×${d.kernel.length} 相关 · ${d.display}`;
    add("原始浮点响应 · 最小 / 最大", d.raw_range.map(v => Number(v.toPrecision(6))).join(" / "));
    add("OpenCV 边界", d.border_type);
    $("metricNote").textContent = "实际核（逐行，已除以核除数）：" +
      d.kernel.map(row => "[" + row.map(v => Number(v.toPrecision(5))).join(", ") + "]").join(" ") +
      "；浮点偏移 " + d.delta + "。";
  } else if (d.op === "fit_canvas") {
    $("metricTitle").textContent = "画布适配 · " + d.params.mode;
    add("输入 → 缩放 → 输出 · 宽×高", [d.input_wh, d.resized_wh, d.output_wh].map((wh) => wh.join("×")).join(" → "));
    add("实际缩放 x, y", d.scale_xy.map((s) => Number(s.toPrecision(6))).join(", "));
    add("补边 · 左上右下", d.pad_ltrb.join(", "));
    add("裁去 · 左上右下", d.crop_ltrb.join(", "));
    add("偏移 x, y · px", d.offset_xy.join(", "));
    $("metricNote").textContent = "框的像素边界坐标：输出 = 输入 × 实际缩放 + 偏移（逐轴）。裁切后超出画布的部分不可见。";
  } else if (d.op === "notch_reject") {
    $("metricTitle").textContent = "周期条纹陷波 · 灰度";
    add("实际中心 (kx, ky)", d.center_bins.join(", "));
    add("选中频点（去重）", d.selected_bins);
    add("衰减强度", d.params.strength + "%");
    add("图像均值 · 前 → 后", d.mean_before.toFixed(3) + " → " + d.mean_after.toFixed(3));
    $("metricNote").textContent = "频率网格 " + d.grid_wh.join(" × ") + "。自动处理共轭峰；直流保留，(0,0) 不处理。回到 8 位时舍入或裁切可能略改均值。";
  } else if (d.op === "histogram_match") {
    $("metricTitle").textContent = "参考直方图匹配 · " + d.params.mode;
    add("匹配强度", d.params.strength + "%");
    add("最大 CDF 差 · 前 → 后", pct(d.cdf_gap_before) + " → " + pct(d.cdf_gap_after));
    add("输入 / 参考亮度级数", d.source_levels + " / " + d.reference_levels);
    add("实际亮度变化像素", d.changed_luma_pixels);
    $("metricNote").textContent = "最大 CDF 差按实际输出亮度统计，0 表示分布一致，不表示图像相同。并列灰阶不会拆分；彩色回转时可能裁切。";
  } else if (d.op === "deltae76") {
    $("metricTitle").textContent = "双图色差 · CIE76";
    for (const [label, key] of [["平均 ΔE", "mean_delta_e"], ["中位 ΔE", "median_delta_e"], ["P95 ΔE", "p95_delta_e"], ["最大 ΔE", "max_delta_e"]]) add(label, Number(d[key].toFixed(3)));
    add("超过 " + d.params.threshold + " ΔE", d.above_count + " / " + d.pixels + " · " + pct(d.above_fraction));
    $("metricNote").textContent = "0 为黑，ΔE ≥ " + d.params.display_max + " 为白；显示截断不影响统计。默认按 sRGB、D65；适用于已对齐像素，不代表物体身份。";
  } else if (d.op === "ssim_map") {
    $("metricTitle").textContent = "灰度结构相似度 · SSIM";
    add("平均 SSIM", Number(d.mean_ssim.toPrecision(7)).toString());
    add("全图像素", d.pixels);
    add("高斯窗口 / σ", d.params.window + " × " + d.params.window + " / " + d.params.sigma);
    $("metricNote").textContent = "白=1、中灰=0、黑=−1。按灰度动态范围 255 计算，边界镜像（REFLECT_101），平均值包含边缘。仅用于已对齐图像，不衡量颜色差异或物体身份。";
  } else if (d.op === "mask_boundary") {
    $("metricTitle").textContent = "掩码边界距离 · 像素中心";
    add("预测 / 标注边界像素", d.pred_edge_px + " / " + d.ref_edge_px);
    for (const [label, key] of [["Hausdorff", "hausdorff_px"], ["HD95", "hd95_px"], ["双向平均", "symmetric_mean_px"]]) add(label, d[key] == null ? "未定义" : Number(d[key].toFixed(3)) + " px");
    for (const [label, key] of [["预测 → 标注", "pred_within"], ["标注 → 预测", "ref_within"]]) add(label + " ≤ " + d.params.tolerance + " px", d[key] == null ? "未定义" : pct(d[key]));
    $("metricNote").textContent = "绿=完全重合、橙=仅预测、蓝=仅标注。HD95 取两方向 P95 的较大值；任一边界为空，距离与容差命中率均未定义。";
  } else if (d.op === "mask_metrics") {
    $("metricTitle").textContent = "掩码评估 · 预测对标注";
    for (const [label, key] of [["绿 · 命中 TP", "tp"], ["橙 · 误检 FP", "fp"], ["蓝 · 漏检 FN", "fn"], ["深灰 · 背景 TN", "tn"]]) add(label, d[key]);
    for (const [label, key] of [["IoU", "iou"], ["Dice", "dice"], ["精确率 Precision", "precision"], ["召回率 Recall", "recall"]]) add(label, d[key] == null ? "未定义" : pct(d[key]));
    $("metricNote").textContent = "只度量对齐像素的前景重叠，不是物体身份分数。分母为零记为未定义（JSON null），两侧全空时四项都未定义。";
  } else if (d.op === "contour_fourier_compare") {
    $("metricTitle").textContent = "傅里叶轮廓 · 正负频率能量配对";
    add("等弧长采样 / 向量长度", d.sample_count + " / " + d.descriptor_length);
    add("输入 / 参考面积 · px²", d.source.area_px2 + " / " + d.reference.area_px2);
    add("输入 / 参考周长 · px", d.source.perimeter_px.toFixed(1) + " / " + d.reference.perimeter_px.toFixed(1));
    add("保留低频能量 · 输入 / 参考", pct(d.source.retained_energy_fraction) + " / " + pct(d.reference.retained_energy_fraction));
    add("L2 距离", d.l2_distance.toFixed(6));
    add("余弦相似度", d.cosine_similarity == null ? "未定义（零向量）" : d.cosine_similarity.toFixed(6));
    const borders = [d.source.touches_border && "输入", d.reference.touches_border && "参考"].filter(Boolean);
    $("metricNote").textContent = "青色为输入、橙色为参考；预览缩放独立于测量。去直流、全谱归一化及正负频率配对，使理想采样对平移、尺度、旋转、循环移位、反向及镜像不变；实际栅格与采样会有误差。低频向量范数 ≤10⁻¹² 时余弦未定义。忽略孔洞和纹理，不代表身份。"
      + (borders.length ? " " + borders.join("、") + "轮廓触边，请检查截断或极性。" : "");
  } else if (d.op === "shape_compare") {
    $("metricTitle").textContent = "剪影距离 · " + d.method;
    add("外轮廓距离 · 越小越近", Number(d.distance.toPrecision(6)).toString());
    add("输入 / 参考面积 · px²", d.source.area_px2 + " / " + d.reference.area_px2);
    const borders = [d.source.touches_border && "输入", d.reference.touches_border && "参考"].filter(Boolean);
    $("metricNote").textContent = "两侧分别取最大外轮廓，忽略内部孔洞；显示缩放不影响全尺寸计算。"
      + (borders.length ? borders.join("、") + "轮廓触边，请检查截断或前景极性。" : "");
  } else if (d.points) {
    add("检测器返回 / 已绘制", d.detected_count + " / " + d.count);
    add("JSON 明细", d.points.length + " / " + d.count);
    add("输入宽 × 高", d.size.join(" × "));
    $("metricNote").textContent =
      "以本步输入左上角为原点，尺度为直径（px）；不同检测器的响应不可直接比较。" +
      (d.op === "orb" ? " ORB 只列响应最高的 100 个点（并列按检测顺序）；方向未知记为 null。" : " 方向为 -1 表示未知。");
  } else {
    add("输入 / 参考关键点", d.keypoints.join(" / "));
    if (d.knn_pairs != null) {
      add("双近邻 / 筛选后候选", d.knn_pairs + " / " + d.candidates);
      const counts = (pass, reject) => pass == null ? "未启用" : pass + " / " + reject;
      add("比值通过 / 剔除", counts(d.ratio_pass, d.ratio_reject));
      add("互检通过 / 剔除", counts(d.mutual_pass, d.mutual_reject));
      if (d.zero_second_distance) add("次近距离为零", d.zero_second_distance);
    } else {
      add("筛选后候选", d.candidates);
    }
    $("metricNote").textContent = "尚未做几何验证，蓝线仅代表候选。";
    if (d.matrix) {
      add("内点 / 占比", d.inliers + " / " + pct(d.inlier_ratio));
      add("内点 RMSE", d.rmse_px.toFixed(2) + " px");
      if (d.coverage !== undefined) {
        add("参考图覆盖", pct(d.coverage));
        add("有效区灰度 MAE", d.mae_gray.toFixed(2));
        if (d.valid_pixels !== undefined) {
          add("有效像素数", d.valid_pixels);
          add("有效区灰度 MSE", d.mse_gray.toFixed(2));
          add("有效区灰度 RMSE", d.rmse_gray.toFixed(2));
          add("有效区灰度 PSNR", d.psnr_gray_db === null ? "∞（有效区灰度完全一致）" : d.psnr_gray_db.toFixed(2) + " dB");
        }
      }
      $("metricNote").textContent =
        d.model + " · 内点 RMSE 按参考图像素计算。低误差仍可能来自重复纹理。" +
        (d.valid_pixels !== undefined ? "灰度指标只统计完整覆盖区；比较时也要看覆盖率。" : "");
      $("matrix").textContent = d.matrix
        .map((r) => r.map((x) => x.toPrecision(6)).join("  "))
        .join("\n");
    }
  }
  const csv = geometryCsv(d, selected + 1);
  if (csv !== null) {
    renderGeometryTable(d);
    const button = $("saveGeometryCsv"), step = selected + 1, rev = revision;
    const name = "step-" + step + "-" + d.op + ".csv";
    button.hidden = button.disabled = false;
    button.title = d.op === "chessboard_corners"
      ? "按 OpenCV 返回顺序导出 " + d.detected_corners + " 个完整内角点，失败时仅表头"
      : d.op === "polar_lines"
      ? "按报告顺序导出全部 " + d.examined_count + " 个已检查峰值；未绘制的有标记且端点为空"
      : "按报告顺序导出全部 " + d.drawn_count + " 个已标注对象；其他仅计数";
    button.onclick = () => {
      if (rev === revision && selected + 1 === step && !button.disabled)
        save(name, csv, "text/csv;charset=utf-8");
    };
  }
  const reports = {};
  data.details.forEach((item, i) => {
    if (item.report) reports[i + 1] = item.report;
  });
  $("saveReport").title = "导出已完成步骤的特征数据，按步骤编号索引";
  $("saveReport").onclick = () =>
    save("features.json", JSON.stringify(reports, null, 2));
}
function schedule(key = "") {
  invalidateGeometryCsv();
  toneEditor?.sync();
  const restriction = duplicateRestriction();
  $("duplicate").disabled = !!restriction;
  $("duplicate").title = restriction || "复制当前参数和启用状态，插入所选步骤之后";
  $("saveMask").hidden = true;
  $("saveMask").onclick = null;
  if (!current?.measured || !steps[selected]?.enabled || !key)
    $("metrics").hidden = true;
  if (current?.id === "match_lines" || current?.id === "register_pair") {
    for (const [name, off] of [
      ["ratio", params.check === "互检"],
      ["tolerance", params.model === "不估计"],
    ]) {
      const field = $("field-" + name);
      field.disabled = field.parentElement.nextElementSibling.disabled = off;
      if (off) field.value = params[name];
    }
  }
  $("metrics").classList.add("stale");
  $("saveReport").disabled = true;
  $("saveReport").onclick = null;
  window.labExperiments?.invalidate();
  if ($("multiBoard").open) $("multiBoard").close();
  window.labStoryboard?.invalidate();
  $("openStory").disabled = !original || recipeTooLarge() || !!$("params").querySelector(":invalid");
  rememberEdit(key);
  saveSession();
  if ($("inspector").open) $("inspector").close();
  if ($("code").open) $("code").close();
  $("compare").disabled = true;
  revision++;
  window.labPixelProbe?.invalidate();
  if ($("colorPicker").open) $("colorPicker").close();
  if ($("frequencyPicker").open) $("frequencyPicker").close();
  if ($("landmarks").open) $("landmarks").close();
  clearTimeout(timer);
  pending = false;
  $("packet").disabled = $("download").disabled = $("python").disabled = true;
  $("save").disabled = !!$("params").querySelector(":invalid");
  if (recipeTooLarge()) {
    $("save").disabled = $("copyRecipe").disabled = true;
    $("after").style.opacity = 0.5;
    $("status").textContent = "配方过大";
    notice("请减少笔画或步骤，配方需为请求中的图片引用预留空间。");
    return;
  }
  $("status").textContent = "更新中…";
  $("duration").textContent = "";
  if (current) $("snippet").textContent = current.implementation;
  for (const label of document.querySelectorAll("#steps small"))
    label.textContent = "…";
  $("after").style.opacity = 0.5;
  notice();
  if ($("params").querySelector(":invalid")) {
    for (const label of document.querySelectorAll("#steps small"))
      label.textContent = "未更新";
    $("status").textContent = "等待有效参数";
    // A fieldset inherits invalidity from its child input; report the actual control.
    const field = $("params").querySelector("input:invalid, select:invalid");
    notice(
      (field.labels?.[0]?.textContent || field.getAttribute("aria-label")) +
        " 允许范围 " +
        field.min +
        "–" +
        field.max +
        "，步长 " +
        field.step +
        "。",
    );
    return;
  }
  timer = setTimeout(() => {
    pending = true;
    render();
  }, 110);
}
async function render() {
  if (busy || !pending) return;
  pending = false;
  busy = true;
  const id = revision;
  try {
    const data = await request(
      "render",
      JSON.stringify({
        token,
        template: templateAsset?.token,
        recipe: recipe(),
        focus: selected,
        preview: intermediate ? selected : -1,
      }),
    );
    if (id !== revision) return;
    display("after", "outMeta", data.image);
    $("after").classList.toggle("alpha", data.image.type === "BGRA");
    $("backLayer").classList.toggle("alpha", data.image.type === "BGRA");
    $("after").style.opacity = 1;
    $("duration").textContent = data.ms + " ms";
    $("script").textContent = data.code;
    if (current && data.code) {
      const line = data.code
        .split("def process(a, template_image=None):")[1]
        .split("\n")
        .filter((s) => s.startsWith("    a = "));
      const position = steps
        .slice(0, selected)
        .filter((step) => step.enabled).length;
      const call = steps[selected].enabled
        ? line[position].trim()
        : "# 此步骤已禁用";
      $("snippet").textContent = current.implementation + "\n" + call;
    }
    measurements(data);
    window.labExperiments?.accept(data);
    $("compare").disabled = $("download").disabled = false;
    $("command").textContent =
      "python lab.py input.png result.png" +
      (steps.some((s) => s.enabled && needsRef(s))
        ? " --template template.png"
        : "") +
      (data.details.some((d) => d.report) ? " --report features.json" : "");
    if (data.details.some((d) => d.report?.mask_pixels !== undefined))
      $("command").textContent += " --mask mask.png";
    $("packet").disabled = $("python").disabled = !data.code;
    $("status").textContent = intermediate
      ? "已更新 · 第 " + (selected + 1) + " 步"
      : "已更新 · 最终结果";
    if (data.warning) notice(data.warning);
    document.querySelectorAll("#steps small").forEach((label, i) => {
      const d = data.details[i];
      label.textContent = !d
        ? "未完成"
        : !steps[i].enabled
          ? "已禁用"
          : d.w + "×" + d.h + " · " + d.channels + "ch · " + (d.cached ? "复用" : d.ms + " ms");
    });
  } catch (e) {
    if (id === revision) {
      invalidateGeometryCsv();
      notice(e.message);
      $("metrics").hidden = true;
      for (const label of document.querySelectorAll("#steps small"))
        label.textContent = "未更新";
      $("status").textContent = "未更新";
    }
  } finally {
    busy = false;
    if (pending) render();
  }
}
function setSource(data, name) {
  sourceNote = data.note || "";
  token = data.token;
  original = data.image;
  zoom = 0;
  $("name").textContent = name;
  display("before", "inMeta", original, data.note ? " · 解码：" + data.note : "");
}
function useImage(data, name) {
  setSource(data, name);
  schedule();
}
async function upload(file) {
  if (!file || !ops) return;
  const seq = ++importing;
  try {
    if (file.size > 12 * 1024 * 1024) throw Error("图片不能大于 12 MiB");
    const data = await request("upload", file);
    if (seq === importing) useImage(data, file.name);
  } catch (e) {
    if (seq === importing) notice(e.message);
  }
}
$("upload").onclick = () => $("file").click();
$("file").onchange = () => {
  upload($("file").files[0]);
  $("file").value = "";
};
window.ondragover = (e) => e.preventDefault();
window.ondrop = (e) => {
  e.preventDefault();
  if (!document.querySelector("dialog[open]")) upload(e.dataTransfer.files[0]);
};
$("reset").onclick = () => {
  steps[selected].params = defaults(current);
  select(selected);
};
$("source").onclick = () => download("source.png", original.url);
$("download").onclick = () => download("result.png", $("after").src);
$("jump").onclick = () => {
  const code = $("script");
  const line =
    code.textContent
      .split("def process(a, template_image=None):")[0]
      .split("\n").length - 1;
  code.scrollTop = line * parseFloat(getComputedStyle(code).lineHeight);
  code.scrollLeft = 0;
};
$("python").onclick = () => {
  $("code").showModal();
  $("jump").click();
};
$("close").onclick = () => $("code").close();
$("savePy").onclick = () => save("lab.py", $("script").textContent);
document.addEventListener("DOMContentLoaded", () => {
  request("init")
    .then((data) => {
      ops = data.ops;
      loadFavoriteOps();
      $("restorePacket").disabled = false;
      for (const item of data.examples)
        $("samples").add(new Option(item.title, item.key));
      $("samples").onchange = async () => {
        const value = $("samples").value;
        $("samples").value = "";
        if (!value) return;
        const seq = ++importing;
        try {
          const data = await request(
            "recall",
            JSON.stringify({ token: value }),
          );
          if (seq === importing)
            useImage(
              data,
              $("samples").querySelector('option[value="' + value + '"]')
                .textContent + ".png",
            );
        } catch (e) {
          if (seq === importing) notice(e.message);
        }
      };
      $("resume").hidden = !checkpoint;
      sample = data.sample;
      $("version").textContent = "cv2 " + data.version;
      for (const c of new Set(ops.map((o) => o.cat)))
        $("filter").add(new Option(c, c));
      choose(ops.find((o) => o.id === "canny"));
      useImage({ token: "sample", image: sample }, "海岬灯塔.png");
      $("multiOpen").disabled = false;
      window.labExperiments?.initialize();
      initializing = false;
      window.gallerySetup(data);
    })
    .catch((e) => notice(e.message));
});
