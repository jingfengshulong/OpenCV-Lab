"use strict";
// 历史记录只保存配方、生成的代码和小图。每次恢复都用当前会话的同一输入重新计算。
window.labExperiments = (() => {
  const board = $("experiments"),
    info = $("variantInfo");
  let pins = [],
    latest = null,
    session = "",
    serial = 0,
    active = null,
    runNo = 0;
  let job = null,
    mode = "pins",
    pinBusy = false;
  const shortType = (meta) =>
    meta.channels === 1 ? "灰度" : meta.channels === 4 ? "BGRA" : "BGR";
  const describe = (meta) => meta.w + " × " + meta.h + " " + shortType(meta);
  const sourceKey = () => JSON.stringify([token, templateAsset?.token || null]);
  const numeric = () =>
    current?.params.filter(
      (p) => !p.kind && !p.options && !$("field-" + p.key)?.disabled,
    ) || [];
  const enabled = () => !!steps[selected]?.enabled;
  const opFor = (key) => ops.find((o) => o.id === key);
  const viewEnd = (state) =>
    state.intermediate ? state.selected : state.steps.length - 1;
  const viewTitle = (state) =>
    state.intermediate ? "第 " + (state.selected + 1) + " 步" : "最终结果";
  const functionName = (step) =>
    step.op === "register_pair" && step.params.model === "仿射"
      ? "cv2.estimateAffine2D"
      : opFor(step.op).fn;
  const signature = (step) =>
    step.op +
    "(" +
    Object.entries(step.params)
      .map(([k, v]) => k + "=" + JSON.stringify(v))
      .join(", ") +
    (opFor(step.op).external ? ", template_image=template_image" : "") +
    ")";
  function updateButtons() {
    $("board").textContent = "对照 " + pins.length;
    $("board").disabled = !original || (!pins.length && !latest);
    $("pin").disabled = !latest || pinBusy || pins.length >= 4;
    $("pin").title =
      pins.length >= 4
        ? "已满，请在对照中删除快照"
        : "保留当前显示的配置和缩略图";
    $("scan").disabled = $("showScan").disabled =
      !enabled() || !numeric().length || !latest;
    $("copyStep").disabled = !latest?.stepCode;
    $("copyPipeline").disabled = !latest?.code;
    $("copyRecipe").disabled = !ops || !!$("params").querySelector(":invalid");
    $("clearPins").disabled = !pins.length;
  }
  function callText() {
    if (!current) return;
    const primary = functionName(steps[selected]);
    $("doc").textContent = primary + " ↗";
    $("nativeCall").textContent =
      current.calls.find((c) => c.startsWith(primary + "(")) ||
      current.calls[0] ||
      primary;
    $("nativeCall").title =
      "实现中的调用表达式，实际分支取决于参数\n" + current.calls.join("\n");
    $("wrapperCall").textContent = !enabled()
      ? "已禁用"
      : $("params").querySelector(":invalid")
        ? "等待有效参数"
        : signature(steps[selected]);
    $("types").textContent = current.source + " → " + current.out;
  }
  function invalidate() {
    latest = null;
    if (session !== sourceKey()) {
      pins = [];
      serial = 0;
      session = sourceKey();
    }
    if (board.open) {
      cancel();
      if (info.open) info.close();
      board.close();
    }
    callText();
    updateButtons();
  }
  function accept(data) {
    latest = {
      frame: data.frame,
      code: data.code,
      previewCode: data.previewCode,
      stepCode: data.stepCode,
      ms: data.ms,
      details: data.details,
    };
    const d = data.details[selected];
    if (current && d) {
      $("types").replaceChildren(
        node("strong", describe(d.input) + " → " + describe(d)),
        node("span", "uint8 · " + d.conversion),
      );
    }
    updateButtons();
    // 用户可在预览尚未返回时先查看已有快照。
    if (board.open && mode === "pins" && !$("variants").querySelector(".live"))
      $("variants").append(
        card(
          buildRecord(snapshot(), latest, $("after").src, "当前配置"),
          "live",
        ),
      );
  }
  function initialize() {
    callText();
    updateButtons();
  }
  async function copyTo(btn, value) {
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
      const text = btn.textContent;
      btn.textContent = "已复制";
      btn.disabled = true;
      setTimeout(() => {
        btn.textContent = text;
        btn.disabled = false;
        updateButtons();
      }, 1000);
    } catch {
      $("copyText").value = value;
      $("manualCopy").showModal();
      $("copyText").select();
    }
  }
  $("endCopy").onclick = () => $("manualCopy").close();
  $("copyStep").onclick = () => copyTo($("copyStep"), latest?.stepCode);
  $("copyPipeline").onclick = () => copyTo($("copyPipeline"), latest?.code);
  $("copyRecipe").onclick = () =>
    copyTo($("copyRecipe"), JSON.stringify(recipe()));
  $("copy").onclick = () => copyTo($("copy"), $("script").textContent);
  function buildRecord(state, data, url, title) {
    return {
      state,
      source: sourceKey(),
      url,
      title,
      frame: data.frame,
      ms: data.ms,
      code: data.previewCode || data.code,
      full: data.code,
    };
  }
  async function thumbnail(url) {
    const img = new Image();
    img.src = url;
    await img.decode();
    const scale = Math.min(
      1,
      640 / Math.max(img.naturalWidth, img.naturalHeight),
    );
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(img.naturalWidth * scale));
    c.height = Math.max(1, Math.round(img.naturalHeight * scale));
    c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
    return c.toDataURL("image/png");
  }
  function keep(record) {
    if (pins.length >= 4 || record.source !== sourceKey()) return false;
    const label = "快照 " + ++serial;
    pins.push({
      ...record,
      title: label + (record.title ? " · " + record.title : ""),
    });
    updateButtons();
    return true;
  }
  $("pin").onclick = async () => {
    const rev = revision,
      data = latest,
      state = snapshot();
    if (!data || pinBusy) return;
    pinBusy = true;
    updateButtons();
    try {
      const url = await thumbnail($("after").src);
      if (rev !== revision || data !== latest) return;
      if (keep(buildRecord(state, data, url, current?.title || "原图"))) {
        $("status").textContent =
          "已保留快照 " + serial + " · 继续调参或打开对照";
      }
    } catch (e) {
      notice("快照未保存 · " + e.message);
    } finally {
      pinBusy = false;
      updateButtons();
    }
  };
  function cardButton(label, action, cls) {
    const btn = node("button", label);
    btn.onclick = action;
    btn.className = cls;
    return btn;
  }
  function applyRecord(record) {
    if (record.source !== sourceKey()) return;
    cancel();
    board.close();
    const state = structuredClone(record.state);
    steps = state.steps;
    intermediate = state.intermediate;
    select(state.selected);
  }
  function inspect(record) {
    active = record;
    $("variantTitle").textContent =
      record.title + " · " + viewTitle(record.state);
    $("variantScript").textContent = record.code;
    $("variantNote").textContent = record.state.intermediate
      ? "下方脚本只运行至预览步骤。恢复时会保留其余步骤。"
      : "下方为生成此结果的完整脚本。";
    const list = $("variantSteps");
    list.replaceChildren();
    record.state.steps.forEach((s, i) => {
      const o = opFor(s.op);
      const row = node("div", "");
      row.append(
        node(
          "strong",
          i +
            1 +
            ". " +
            o.title +
            " · " +
            functionName(s) +
            (s.enabled ? "" : " · 禁用") +
            (i > viewEnd(record.state) ? " · 预览之后" : ""),
        ),
        node("code", signature(s)),
      );
      list.append(row);
    });
    if (record.state.intermediate && record.full)
      list.append(
        cardButton(
          "下载完整流水线",
          () => save("pipeline.py", record.full),
          "allCode",
        ),
      );
    info.showModal();
    info.scrollTop = 0;
  }
  $("copyVariant").onclick = () => copyTo($("copyVariant"), active?.code);
  $("saveVariant").onclick = () => save("experiment.py", active.code);
  $("exitInfo").onclick = () => info.close();
  info.onclose = () => {
    active = null;
    $("variantScript").textContent = "";
    $("variantSteps").replaceChildren();
  };
  function card(record, kind) {
    const el = node("section", "");
    el.className = "variant " + kind;
    const art = new Image();
    art.alt = record.title;
    art.src = record.url;
    const { width, height } = record.frame;
    el.append(
      node("h3", record.title),
      art,
      node(
        "small",
        viewTitle(record.state) +
          " · " +
          width +
          "×" +
          height +
          " · " +
          shortType(record.frame) +
          " · " +
          record.ms +
          " ms",
      ),
    );
    const step = record.state.steps[record.state.selected];
    if (step) {
      el.append(
        node(
          "strong",
          "第 " + (record.state.selected + 1) + " 步 · " + functionName(step),
        ),
        node("code", signature(step)),
      );
    }
    const buttons = node("div", "");
    buttons.className = "bar";
    if (kind !== "live")
      buttons.append(
        cardButton(
          kind === "stored" ? "恢复" : "应用",
          () => applyRecord(record),
          "primary restore",
        ),
      );
    buttons.append(cardButton("函数与代码", () => inspect(record), "readCode"));
    if (kind === "stored")
      buttons.append(
        cardButton(
          "移除",
          () => {
            pins = pins.filter((p) => p !== record);
            showPins();
          },
          "unpin",
        ),
      );
    if (kind === "trial") {
      const add = cardButton(
        "＋ 快照",
        () => {
          if (keep(record)) {
            add.disabled = true;
            add.textContent = "已保留";
            $("showPins").textContent = "快照 " + pins.length;
          } else $("feedback").textContent = "快照已满，请先移除一项。";
        },
        "keepTrial",
      );
      buttons.append(add);
    }
    el.append(buttons);
    return el;
  }
  function switchMode(next) {
    cancel();
    mode = next;
    $("showPins").textContent = "快照 " + pins.length;
    $("showPins").classList.toggle("active", next === "pins");
    $("showScan").classList.toggle("active", next === "scan");
    $("sweepControls").hidden = next !== "scan";
    $("clearPins").hidden = next !== "pins";
    $("variants").replaceChildren();
    $("feedback").textContent = "";
    updateButtons();
    if (!board.open) board.showModal();
    board.scrollTop = 0;
  }
  function showPins() {
    switchMode("pins");
    $("boardHelp").textContent =
      "同一输入最多保留 4 份快照。更换原图、模板或刷新会清空。恢复时按原分辨率重新计算。";
    const container = $("variants");
    const source = node("section", "");
    source.className = "variant inputSource";
    const art = new Image();
    art.src = original.url;
    art.alt = "原图";
    source.append(
      node("h3", "原图 · " + $("name").textContent),
      art,
      node(
        "small",
        original.width + "×" + original.height + " · " + original.type,
      ),
    );
    container.append(source);
    for (const p of pins) container.append(card(p, "stored"));
    if (latest)
      container.append(
        card(
          buildRecord(snapshot(), latest, $("after").src, "当前配置"),
          "live",
        ),
      );
    if (!pins.length)
      $("feedback").textContent =
        "先点主界面的「＋ 快照」，再换算子或调整参数。";
  }
  function maxTrials() {
    const heavy = steps.some(
      (s) =>
        s.enabled &&
        [
          "grabcut",
          "circles",
          "nlmeans",
          "skeleton",
          "quantize",
          "watershed",
          "match_lines",
          "register_pair",
          "seed_cut",
          "retouch",
        ].includes(s.op),
    );
    const large =
      original.width * original.height > 1500000 ||
      latest?.details.some((d) => d.w * d.h > 1500000);
    return heavy || large || steps.length > 8 ? 3 : 6;
  }
  function variable() {
    return numeric().find((p) => p.key === $("variable").value);
  }
  function suggest() {
    cancel();
    $("variants").replaceChildren();
    $("feedback").textContent = "";
    const p = variable();
    if (!p) return;
    const index = Math.round((params[p.key] - p.min) / p.step);
    const max = Math.floor((p.max - p.min) / p.step + 1e-7);
    const step = Math.max(1, Math.round(max / 12)),
      n = Math.min(3, max + 1);
    const start = Math.max(0, Math.min(max - (n - 1) * step, index - step));
    $("values").value = Array.from(
      { length: n },
      (_, i) => +(p.min + (start + i * step) * p.step).toFixed(6),
    ).join(", ");
    $("limits").textContent =
      p.min +
      "–" +
      p.max +
      " · 步长 " +
      p.step +
      " · 当前 " +
      params[p.key] +
      " · 输入 3–" +
      maxTrials() +
      " 个不同值，逗号分隔";
  }
  function showScan() {
    if (!enabled() || !numeric().length || !latest) return;
    switchMode("scan");
    $("boardHelp").textContent =
      "调整第 " +
      (selected + 1) +
      " 步「" +
      current.title +
      "」的一个数值，其他步骤不变。逐项全分辨率计算，展示" +
      (intermediate ? "当前步骤" : "最终结果") +
      "的缩略图。";
    const field = $("variable");
    field.replaceChildren();
    for (const p of numeric()) field.add(new Option(p.label, p.key));
    suggest();
  }
  function cancel() {
    runNo++;
    if (job) job.abort();
    job = null;
    $("startScan").disabled = false;
    $("stopScan").disabled = true;
  }
  function parseValues(p) {
    const fields = $("values")
      .value.trim()
      .split(/[，,;；\s]+/)
      .filter(Boolean);
    if (fields.length < 3 || fields.length > maxTrials())
      throw Error("本次可比较 3–" + maxTrials() + " 个数值。");
    const values = fields.map((v) => {
      if (!/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(v))
        throw Error("请输入十进制数值，各值以逗号分隔。");
      const value = Number(v),
        idx = (value - p.min) / p.step;
      if (
        !Number.isFinite(value) ||
        value < p.min ||
        value > p.max ||
        Math.abs(idx - Math.round(idx)) > 1e-7
      )
        throw Error(v + " 超出范围或不符合步长 " + p.step);
      return +(p.min + Math.round(idx) * p.step).toFixed(6);
    });
    if (new Set(values).size !== values.length)
      throw Error("请使用互不相同的取值。");
    return values;
  }
  async function sweep() {
    cancel();
    const id = runNo,
      rev = revision,
      p = variable();
    const container = $("variants");
    container.replaceChildren();
    const feedback = $("feedback");
    let values;
    try {
      values = parseValues(p);
    } catch (e) {
      feedback.textContent = e.message;
      return;
    }
    const controller = (job = new AbortController());
    $("startScan").disabled = true;
    $("stopScan").disabled = false;
    const currentRun = () =>
      id === runNo && rev === revision && board.open && mode === "scan";
    let good = 0;
    for (const [i, value] of values.entries()) {
      if (!currentRun()) return;
      const state = snapshot();
      state.steps[state.selected].params[p.key] = value;
      const title = p.label + " = " + value;
      feedback.textContent =
        "计算 " + (i + 1) + " / " + values.length + " · " + title;
      try {
        const data = await request(
          "render",
          JSON.stringify({
            token,
            template: templateAsset?.token,
            recipe: { version: 1, steps: state.steps },
            preview: state.intermediate ? state.selected : -1,
            thumbnail: true,
          }),
          controller.signal,
        );
        if (!currentRun()) return;
        if (data.warning) throw Error(data.warning);
        const trial = buildRecord(state, data, data.image.url, title);
        container.append(card(trial, "trial"));
        good++;
      } catch (e) {
        if (!currentRun()) return;
        const failed = node("section", "");
        failed.className = "variant failed";
        failed.append(node("h3", title), node("p", e.message));
        container.append(failed);
      }
    }
    if (currentRun()) {
      feedback.textContent =
        "已完成 · " +
        good +
        " / " +
        values.length +
        " 组有效。应用后重新计算完整预览。";
      cancel();
    }
  }
  $("variable").onchange = suggest;
  $("values").oninput = () => {
    cancel();
    $("variants").replaceChildren();
    $("feedback").textContent = "";
  };
  $("startScan").onclick = sweep;
  $("stopScan").onclick = () => {
    cancel();
    $("feedback").textContent = "已停止，保留已完成的结果。";
  };
  $("board").onclick = $("showPins").onclick = showPins;
  $("scan").onclick = $("showScan").onclick = showScan;
  $("exitBoard").onclick = () => {
    cancel();
    board.close();
  };
  board.onclose = () => {
    if (!board.open) {
      cancel();
      $("variants").replaceChildren();
    }
  };
  $("clearPins").onclick = () => {
    pins = [];
    showPins();
  };
  return { initialize, invalidate, accept };
})();
