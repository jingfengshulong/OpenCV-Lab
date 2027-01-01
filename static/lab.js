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
let lastEdit = "",
  editTime = 0;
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
$("resume").onclick = async () => {
  if (!checkpoint) return;
  const rev = revision,
    state = checkpoint;
  $("resume").disabled = true;
  try {
    const data = await request("recipe", JSON.stringify(state.recipe));
    const source =
      state.token === "sample"
        ? { token: "sample", image: sample }
        : await request("recall", JSON.stringify({ token: state.token }));
    const patch = state.patch
      ? await request(
          "recall",
          JSON.stringify({ token: state.patch.token, kind: "template" }),
        ).catch(() => null)
      : null;
    if (rev !== revision) return;
    templateSeq++;
    importing++;
    loading++;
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
    useImage({ ...source, note: state.note }, state.name);
    select(selected);
    $("resume").hidden = true;
  } catch (e) {
    notice("无法恢复编辑 · " + e.message);
  } finally {
    $("resume").disabled = false;
  }
};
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
    const now = performance.now();
    if (!key || lastEdit !== key || now - editTime > 500)
      undoStack.push(previous);
    if (undoStack.length > 60) undoStack.shift();
    lastEdit = key;
    editTime = now;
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
  lastEdit = "";
  select(state.selected);
  restoring = false;
}
$("undo").onclick = () => restoreEdit(undoStack, redoStack);
$("redo").onclick = () => restoreEdit(redoStack, undoStack);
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
    (templateAsset.note ? " · 源 " + templateAsset.note : "");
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
async function atlasReference() {
  const data = await request(
    "recall",
    JSON.stringify({ token: "atlas", kind: "template" }),
  );
  return { ...data, name: "航图原版.png" };
}
$("atlasRef").onclick = async () => {
  const id = ++templateSeq;
  try {
    const ref = await atlasReference();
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
async function request(path, body, signal) {
  const res = await fetch(
    "/api/" + path,
    body
      ? {
          signal,
          method: "POST",
          headers: {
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
  if (!res.ok)
    throw Error(
      (await res.json().catch(() => ({}))).error || "请求失败 " + res.status,
    );
  return res.json();
}
function download(name, href) {
  const a = node("a", "");
  a.href = href;
  a.download = name;
  a.click();
}
function save(name, text) {
  const url = URL.createObjectURL(
    new Blob([text], { type: "text/plain;charset=utf-8" }),
  );
  download(name, url);
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
function display(id, label, image, extra = "") {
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
function library() {
  const list = $("library");
  const query = $("search").value.trim().toLowerCase();
  const filtered = ops.filter(
    (o) =>
      (!$("filter").value || o.cat === $("filter").value) &&
      [o.title, o.cat, o.fn, o.id, o.desc]
        .join(" ")
        .toLowerCase()
        .includes(query),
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
      line.append(item, plus);
      list.append(line);
    }
  }
  if (!filtered.length) list.append(node("p", "没有匹配的算子"));
}
$("search").oninput = $("filter").onchange = library;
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
function select(i) {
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
  list.replaceChildren();
  if (!steps.length) list.append(node("p", "点击左侧算子，开始第一步。"));
  steps.forEach((step, i) => {
    const btn = node(
      "button",
      i + 1 + "　" + ops.find((o) => o.id === step.op).title,
    );
    btn.append(node("small", step.enabled ? "计算中…" : "已禁用"));
    btn.classList.toggle("active", i === selected);
    btn.classList.toggle("off", !step.enabled);
    btn.onclick = () => select(i);
    list.append(btn);
  });
  const active = list.querySelector(".active");
  if (active)
    list.scrollLeft =
      active.offsetLeft - list.clientWidth / 2 + active.offsetWidth / 2;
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
function recipe() {
  return { version: 1, steps };
}
$("save").onclick = () => save("recipe.json", JSON.stringify(recipe()));
$("load").onclick = () => $("json").click();
let loading = 0;
async function loadRecipe(src) {
  const seq = ++loading;
  const rev = revision;
  try {
    if (src.size > 65536) throw Error("配方不能超过 64 KiB");
    const text =
      typeof src === "string"
        ? await (await fetch("/recipes/" + src + ".json")).text()
        : await src.text();
    const data = await request("recipe", JSON.stringify(JSON.parse(text)));
    if (seq !== loading || rev !== revision) return;
    const pairDemo = typeof src === "string" && src.startsWith("atlas-");
    let pair, subject;
    const demo = typeof src === "string" ? src.split("-")[0] : "";
    if (["shell", "damage", "flange"].includes(demo)) {
      subject = await request("recall", JSON.stringify({ token: demo }));
      if (seq !== loading || rev !== revision) return;
    }
    if (pairDemo) {
      pair = await Promise.all([
        request("recall", JSON.stringify({ token: "oblique" })),
        atlasReference(),
      ]);
      if (seq !== loading || rev !== revision) return;
    }
    if (data.steps.some(needsRef)) {
      templateSeq++;
      templateAsset = pair?.[1] || null;
      showTemplate();
    }
    steps = data.steps;
    intermediate = false;
    const need = steps.findIndex((s) => s.enabled && needsRef(s));
    select(!pair && need >= 0 ? need : steps.length - 1);
    if (subject) {
      importing++;
      useImage(
        subject,
        $("samples").querySelector('option[value="' + demo + '"]').textContent +
          ".png",
      );
    }
    if (pair) {
      importing++;
      useImage(pair[0], "斜拍航图.png");
    }
  } catch (e) {
    if (seq === loading && rev === revision)
      notice(
        "载入失败 · " +
          (e instanceof SyntaxError ? "JSON 格式错误" : e.message),
      );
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
function form() {
  const o = current;
  $("drawMarks").hidden = !o.paint;
  if (o.paint)
    $("drawMarks").textContent =
      "在本步输入图上标注 · " + params.marks.length + " 笔";
  $("editGeo").hidden = !o.editor;
  $("editGeo").textContent =
    o.editor === "quad" ? "在本步输入图上选四点" : "在本步输入图上框选";
  $("templateTools").hidden = !o.external;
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
  for (const p of o.params) {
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
        schedule(selected + "-" + p.key);
      };
      box.append(field);
    } else {
      const slider = document.createElement("input");
      Object.assign(slider, {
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
      field.oninput = () => {
        if (field.validity.valid) {
          params[p.key] = field.valueAsNumber;
          slider.value = field.value;
        }
        schedule(selected + "-" + p.key);
      };
      slider.oninput = () => {
        field.value = slider.value;
        field.oninput();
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
  }
}
function measurements(data) {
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
  $("metricTitle").textContent = d.method
    ? d.method + " · " + d.norm
    : "本步关键点";
  $("transform").hidden = !d.matrix;
  if (d.op === "phase_shift") {
    $("metricTitle").textContent = "相位相关 · 输入 → 参考";
    add("水平 px", d.dx.toFixed(3));
    add("垂直 px", d.dy.toFixed(3));
    add("峰响应", d.response.toFixed(4));
    $("metricNote").textContent = "右、下为正。峰响应衡量相关峰集中度，不能作为匹配概率。";
  } else if (d.mask_pixels !== undefined) {
    $("metricTitle").textContent =
      d.op === "retouch" ? "待修补区域" : "掩码统计";
    add("选中像素", d.mask_pixels);
    add("面积占比", pct(d.fraction));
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
    $("metricTitle").textContent = "全图差异";
    add("灰度 MAE", d.mae_gray.toFixed(2));
    add("最大灰度差", d.max_gray);
    $("metricNote").textContent =
      "两图先转灰度，统计包含所有像素。显示增益不影响数值。";
  } else if (d.points) {
    add("已显示点数", d.count);
    add("输入宽 × 高", d.size.join(" × "));
    $("metricNote").textContent =
      "以本步输入左上角为原点，JSON 含位置、尺度、方向和响应。";
  } else {
    add("输入 / 参考关键点", d.keypoints.join(" / "));
    add("筛选后候选", d.candidates);
    $("metricNote").textContent = "尚未做几何验证，蓝线仅代表候选。";
    if (d.matrix) {
      add("内点 / 占比", d.inliers + " / " + pct(d.inlier_ratio));
      add("内点 RMSE", d.rmse_px.toFixed(2) + " px");
      if (d.coverage !== undefined) {
        add("参考图覆盖", pct(d.coverage));
        add("有效区灰度 MAE", d.mae_gray.toFixed(2));
      }
      $("metricNote").textContent =
        d.model + " · 误差按参考图像素计算。低误差仍可能来自重复纹理。";
      $("matrix").textContent = d.matrix
        .map((r) => r.map((x) => x.toPrecision(6)).join("  "))
        .join("\n");
    }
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
  rememberEdit(key);
  saveSession();
  if ($("inspector").open) $("inspector").close();
  if ($("code").open) $("code").close();
  $("compare").disabled = true;
  revision++;
  clearTimeout(timer);
  pending = false;
  $("download").disabled = $("python").disabled = true;
  $("save").disabled = !!$("params").querySelector(":invalid");
  if (new Blob([JSON.stringify(recipe())]).size > 64000) {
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
    const field = $("params").querySelector(":invalid");
    notice(
      field.labels[0].textContent +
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
    $("python").disabled = !data.code;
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
          : d.w + "×" + d.h + " · " + d.channels + "ch · " + d.ms + " ms";
    });
  } catch (e) {
    if (id === revision) {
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
function useImage(data, name) {
  sourceNote = data.note || "";
  token = data.token;
  original = data.image;
  zoom = 0;
  $("name").textContent = name;
  display("before", "inMeta", original, data.note ? " · 源 " + data.note : "");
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
