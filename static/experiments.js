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
    runNo = 0,
    scanRun = null;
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
    $("exportStep").disabled = $("copyStep").disabled = !latest?.stepCode;
    $("copyPipeline").disabled = !latest?.code;
    $("copyRecipe").disabled = !ops || !!$("params").querySelector(":invalid");
    $("clearPins").disabled = !pins.length;
    updateSheetButton();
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
    if (stepRequest) clearStepExport();
    if (stepDialog.open) stepDialog.close();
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
      warning: !!data.warning,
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
  // Reuse the accepted script. Fetch only the prefix, and only on demand.
  const stepDialog = $("stepExport");
  let stepRequest = null;
  function clearStepExport() {
    stepRequest?.abort();
    stepRequest = null;
    $("stepFiles").replaceChildren();
    $("stepCommand").textContent = $("stepInfo").textContent = "";
  }
  stepDialog.onclose = () => {
    if (!stepDialog.open) clearStepExport();
  };
  $("exitStepExport").onclick = () => stepDialog.close();
  $("exportStep").onclick = async () => {
    if (!latest?.stepCode || !enabled() || stepDialog.open) return;
    clearStepExport();
    const controller = stepRequest = new AbortController();
    const rev = revision;
    const active = () => !controller.signal.aborted && stepDialog.open && rev === revision;
    const {previous} = labImageStats.comparisonStep(steps, selected);
    const source = previous < 0 ? "原图" : `第 ${previous + 1} 步输出`;
    $("stepTitle").textContent = `仅第 ${selected + 1} 步 · ${current.title}`;
    $("stepInfo").textContent = `正在读取${source}…`;
    stepDialog.showModal();
    try {
      const frame = await stepInput(null, controller.signal, previous + 1);
      if (!active()) return;
      const expected = latest.details[selected].input;
      if (frame.width !== expected.w || frame.height !== expected.h ||
          frame.type !== shortType(expected))
        throw Error("输入尺寸或通道与预览不符，请刷新预览");
      const step = steps[selected];
      const ref = needsRef(step) ? templateAsset?.image : null;
      if (needsRef(step) && !ref) throw Error("请重新导入参考图");
      // The standalone decoder has a 12 MiB limit per file. Work with the
      // base64 length to avoid allocating another full-size image buffer.
      for (const image of [frame, ref].filter(Boolean)) {
        if (image.url.length - image.url.indexOf(",") - 1 > 16 * 1024 ** 2)
          throw Error("输入或参考 PNG 超过脚本的 12 MiB 限制，请减小尺寸");
      }
      const code = latest.stepCode;
      const json = JSON.stringify(recipe([step]));
      const button = (id, label, action) => {
        const b = node("button", label);
        b.id = id;
        b.onclick = () => { if (active()) action(); };
        $("stepFiles").append(b);
      };
      button("stepInputPng", "输入 PNG", () => download("input.png", frame.url));
      if (ref)
        button("stepReference", step.op === "mask_logic" ? "参考掩码 PNG" : "参考 PNG",
          () => download("template.png", ref.url));
      button("stepPython", "Python 脚本", () => save("lab.py", code));
      button("stepRecipe", "单步 JSON", () => save("step.json", json, "application/json"));
      $("stepInfo").textContent =
        `输入来自${source} · ${frame.width} × ${frame.height} · ${frame.type}。` +
        "将输入 PNG 和脚本保存到同一目录。" +
        (ref ? "请同时下载参考图 template.png。" : "") +
        (current.paint ? "可用 --mask 另存二值掩码，请用新文件名。" : "");
      $("stepCommand").textContent = "python lab.py input.png result.png" +
        (ref ? " --template template.png" : "") +
        (current.paint ? " --mask mask.png" : "");
    } catch (error) {
      if (active()) $("stepInfo").textContent = "无法导出本步 · " + error.message;
    }
  };
  $("copyStep").onclick = () => copyTo($("copyStep"), latest?.stepCode);
  $("copyPipeline").onclick = () => copyTo($("copyPipeline"), latest?.code);
  $("copyRecipe").onclick = () =>
    copyTo($("copyRecipe"), JSON.stringify(recipe()));
  $("copy").onclick = () => copyTo($("copy"), $("script").textContent);
  // 只摘取报告的顶层数值；保留 null，不把点集、矩阵或整张 report 存入快照。
  function scalarReports(state, details) {
    return (details || []).flatMap((detail, i) =>
      Object.entries(detail.report || {}).flatMap(([field, value]) =>
        value === null || Number.isFinite(value)
          ? [{ step: i + 1, op: state.steps[i].op, field, value }]
          : [],
      ),
    );
  }
  const { metricKey, reading, rank } = labScanRanking;
  const metricName = (m) => `第 ${m.step} 步 · ${m.op} · ${m.field}`;
  const trialCards = new WeakMap();
  const displayValue = (value) => value === null ? "未定义（null）" : String(value);
  function metricText(measurements, metric) {
    if (!metric) return "无数值报告";
    const { measurement, value } = reading(measurements, metric);
    return metricName(metric) + "：" + (measurement === "missing" ? "未返回" : displayValue(value));
  }
  function enableExports(enabled, csv = enabled) {
    $("saveTable").disabled = !enabled;
    $("saveCsv").disabled = !csv;
  }
  function resetTable() {
    scanRun = null;
    $("rankOrder").value = "";
    showHeatmap();
    showRanking();
    $("scanMetric").replaceChildren(new Option("暂无数值报告", ""));
    $("scanMetric").disabled = true;
    enableExports(false);
  }
  function selectedMetric() {
    return scanRun?.metrics.get($("scanMetric").value) || null;
  }
  function collectMetrics(measurements) {
    const select = $("scanMetric");
    for (const { step, op, field } of measurements) {
      const metric = { step, op, field }, key = metricKey(metric);
      if (scanRun.metrics.has(key)) continue;
      if (!scanRun.metrics.size) select.replaceChildren();
      scanRun.metrics.set(key, metric);
      select.add(new Option(metricName(metric), key));
      select.disabled = false;
    }
  }
  function showHeatmap() {
    const run = scanRun, metric = selectedMetric(), panel = $("scanHeat"), grid = $("heatGrid");
    panel.hidden = !metric || run.axes.length !== 2 || run.status === "running";
    grid.replaceChildren();
    if (panel.hidden) { panel.open = false; return; }
    const { cells, min, max } = labScanRanking.heatmap(run.rows, run.planned, metric);
    const [xs, ys] = run.axisValues, [x, y] = run.axes;
    const range = min === null ? "无有限数值" : min === max ? "所有有限值均为 " + min
      : `浅色 ${min} → 深色 ${max}`;
    $("heatLegend").textContent = range + "。颜色只表示数值大小，不表示优劣；选择单元格可定位卡片。";
    grid.createCaption().textContent = metricName(metric);
    const heading = (row, text, scope) => {
      const th = node("th", String(text));
      th.scope = scope;
      row.append(th);
    };
    const header = grid.createTHead().insertRow(), body = grid.createTBody();
    heading(header, `行：${x} ／ 列：${y}`, "col");
    for (const v of ys) heading(header, v, "col");
    const labels = { missing: "未返回", undefined: "未定义", error: "失败", unrun: "未完成" };
    for (const [i, xv] of xs.entries()) {
      const tr = body.insertRow();
      heading(tr, xv, "row");
      for (const [j, yv] of ys.entries()) {
        const idx = i * ys.length + j, c = cells[idx], td = tr.insertCell();
        const label = c.state === "value" ? String(c.value) : labels[c.state];
        const el = trialCards.get(run.rows[idx]);
        if (!el) { td.textContent = label; continue; }
        const btn = cardButton(label, () => {
          if (!btn.isConnected || scanRun !== run || run.revision !== revision ||
              !board.open || mode !== "scan" || !el.isConnected) return;
          const h = el.querySelector("h3");
          h.tabIndex = -1;
          el.scrollIntoView({ block: "center" });
          h.focus({ preventScroll: true });
        }, "heatCell");
        btn.setAttribute("aria-label", `${x} = ${xv}，${y} = ${yv}：${label}；定位卡片`);
        if (c.state === "value") btn.style.backgroundColor = `hsl(212 62% ${97 - 26 * c.shade}%)`;
        td.append(btn);
      }
    }
  }
  function showRanking() {
    const run = scanRun, metric = selectedMetric(), direction = $("rankOrder").value;
    const available = !!metric && run.status !== "running";
    $("rankOrder").disabled = !available;
    $("scanRanking").hidden = !available || !direction;
    $("rankChoices").replaceChildren();
    if ($("scanRanking").hidden) return;
    const { candidates, counts } = rank(run.rows, run.planned, metric, direction);
    $("rankSummary").textContent = `可排名 ${candidates.length}/${run.planned} 组 · 未返回 ${counts.missing} · 未定义/非有限 ${counts.undefined} · 失败 ${counts.error} · 未完成 ${counts.unrun}。最多列出 3 组，同值按扫描顺序；点击定位，不会自动应用。`;
    for (const [position, entry] of candidates.slice(0, 3).entries()) {
      const el = trialCards.get(run.rows[entry.index]);
      const label = `${position + 1}. ${el.querySelector("h3").textContent}：${entry.value}`;
      const button = cardButton(label, () => {
        if (scanRun !== run || run.revision !== revision || !board.open || !el.isConnected) return;
        el.scrollIntoView({ block: "center" });
        el.querySelector(".restore").focus({ preventScroll: true });
      }, "rankChoice");
      button.title = "定位结果卡片；不会自动应用";
      $("rankChoices").append(button);
    }
  }
  $("rankOrder").onchange = showRanking;
  function showMetric() {
    const metric = selectedMetric();
    for (const row of scanRun?.rows || []) {
      const line = trialCards.get(row)?.querySelector(".measurement");
      if (line) line.textContent = metricText(row.measurements, metric);
    }
    showHeatmap();
    showRanking();
  }
  $("scanMetric").onchange = showMetric;
  function exportTable(format) {
    if (!scanRun || (format === "csv" && !scanRun.rows.length) || scanRun.status === "running" ||
        scanRun.revision !== revision || !board.open || mode !== "scan") return;
    const { scanStep, scanOp, axes, axisValues, planned, status, baseRecipe, previewStep, rows } = scanRun;
    const metric = selectedMetric();
    const results = rows.map((row) => ({
      ...row,
      ...(row.status === "error"
        ? { measurement: "error", value: null }
        : reading(row.measurements, metric)),
    }));
    const report = {
      version: 1, scanStep, scanOp, axes, axisValues: axisValues.slice(0, axes.length),
      planned, status, baseRecipe, previewStep, metric, rankOrder: $("rankOrder").value || null, results,
    };
    if (format === "csv") save("scan-results.csv", scanCsv(report), "text/csv;charset=utf-8");
    else save("scan-results.json", JSON.stringify(report, null, 2));
  }
  $("saveTable").onclick = () => exportTable("json");
  $("saveCsv").onclick = () => exportTable("csv");
  function buildRecord(state, data, url, title) {
    return {
      state,
      source: sourceKey(),
      url,
      title,
      warning: !!data.warning,
      frame: data.frame,
      ms: data.ms,
      code: data.previewCode || data.code,
      full: data.code,
      measurements: scalarReports(state, data.details),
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
      ? "下方脚本只运行至预览步骤。下载完整配方 JSON 或恢复时会保留其余步骤；JSON 不含图片和预览位置。"
      : "下方为生成此结果的完整脚本。配方 JSON 不含图片。";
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
      for (const m of record.measurements.filter((m) => m.step === i + 1))
        row.append(node("small", m.field + "：" + displayValue(m.value)));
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
  $("saveVariant").onclick = () => {
    if (active && info.open && active.source === sourceKey()) save("experiment.py", active.code);
  };
  $("saveVariantRecipe").onclick = () => {
    if (!active || !info.open || active.source !== sourceKey()) return;
    // Use the same compact format as the main recipe export, so a valid
    // near-limit recipe remains importable under the existing request cap.
    save("experiment-recipe.json", JSON.stringify(recipe(active.state.steps)), "application/json");
  };
  $("exitInfo").onclick = () => info.close();
  info.onclose = () => {
    active = null;
    $("variantScript").textContent = "";
    $("variantSteps").replaceChildren();
  };
  // The comparison is a view of existing cards, never a new render. Exclude
  // filenames, full recipes/code and arbitrary string or array parameters.
  const sheetRows = new WeakMap();
  const saveComparison = $("saveComparison");
  let saving = null;
  function watchRow(el, row) {
    sheetRows.set(el, row);
    row.img.addEventListener("load", updateSheetButton, { once: true });
    row.img.addEventListener("error", updateSheetButton, { once: true });
  }
  function visibleRows() {
    if (!board.open || mode !== "pins" || !latest || latest.warning) return null;
    const cards = Array.from($("variants").children);
    if (cards.length !== pins.length + 2 || !cards[0].classList.contains("inputSource") ||
        !cards.at(-1).classList.contains("live")) return null;
    const rows = cards.map(el => sheetRows.get(el));
    return rows.every(r => r && !r.warning && r.w > 0 && r.h > 0 &&
      r.img.complete && r.img.naturalWidth > 0) ? rows : null;
  }
  function updateSheetButton() {
    saveComparison.hidden = mode !== "pins";
    saveComparison.disabled = !!saving || !visibleRows();
  }
  function sheetNote(record, step) {
    if (record.pinnedMetric) return metricText(record.measurements, record.pinnedMetric);
    if (!step) return "无处理步骤";
    const op = opFor(step.op);
    const values = op.params.flatMap(p => {
      const v = step.params[p.key];
      return Number.isFinite(v) || typeof v === "boolean" || p.options?.includes(v)
        ? [p.key + "=" + v] : [];
    });
    return ((step.enabled ? "" : "已禁用 · ") + functionName(step) +
      (values.length ? " · " + values.slice(0, 3).join(", ") + (values.length > 3 ? ", …" : "") : ""));
  }
  saveComparison.onclick = async () => {
    const rows = visibleRows();
    if (!rows || saving) return;
    const rev = revision;
    const currentSheet = () => rev === revision && visibleRows()?.[0] === rows[0];
    saving = rows;
    updateSheetButton();
    try {
      const canvas = labContactSheet({ rows, heading: "OpenCV Lab · 快照对照",
        summary: "原图 / " + pins.length + " 份快照 / 当前配置", withNotes: true });
      const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
      if (!currentSheet()) return;
      if (!blob) throw Error("浏览器未能编码 PNG");
      const url = URL.createObjectURL(blob);
      try { download("opencv-comparison.png", url); }
      finally { setTimeout(() => URL.revokeObjectURL(url), 5000); }
    } catch (e) {
      if (currentSheet()) $("feedback").textContent = "未导出对照图：" + e.message;
    } finally {
      saving = null;
      updateSheetButton();
    }
  };
  function card(record, kind) {
    const el = node("section", "");
    el.className = "variant " + kind;
    const originRun = kind === "trial" ? scanRun : null;
    const currentCard = () => board.open && el.isConnected && record.source === sourceKey() &&
      (!originRun || (originRun === scanRun && originRun.revision === revision));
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
    if (kind === "live" || kind === "stored") {
      watchRow(el, { title: record.title, img: art, w: width, h: height,
        warning: record.warning, state: viewTitle(record.state),
        meta: width + "×" + height + " · " + shortType(record.frame),
        note: sheetNote(record, step) });
    }
    if (step) {
      el.append(
        node(
          "strong",
          "第 " + (record.state.selected + 1) + " 步 · " + functionName(step),
        ),
        node("code", signature(step)),
      );
    }
    if (kind === "trial" || record.pinnedMetric) {
      const line = node("small", metricText(record.measurements, record.pinnedMetric || selectedMetric()));
      line.className = "measurement";
      el.append(line);
    }
    const buttons = node("div", "");
    buttons.className = "bar";
    if (kind !== "live")
      buttons.append(
        cardButton(
          kind === "stored" ? "恢复" : "应用",
          () => {
            if (!currentCard()) return;
            applyRecord(record);
          },
          "primary restore",
        ),
      );
    buttons.append(cardButton("函数与代码", () => {
      if (!currentCard()) return;
      inspect(record);
    }, "readCode"));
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
          if (!currentCard()) return;
          if (keep({ ...record, pinnedMetric: selectedMetric() })) {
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
    resetTable();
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
    watchRow(source, { title: "原图", img: art, w: original.width, h: original.height,
      state: "输入", meta: original.width + "×" + original.height + " · " + original.type });
    container.append(source);
    for (const p of pins) container.append(card(p, "stored"));
    if (latest)
      container.append(
        card(
          buildRecord(snapshot(), latest, $("after").src, "当前配置"),
          "live",
        ),
      );
    updateSheetButton();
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
          "polar_lines",
          "nlmeans",
          "skeleton",
          "guo_hall",
          "quantize",
          "watershed",
          "match_lines",
          "register_pair",
          "ecc_align",
          "mask_boundary",
          "seed_cut",
          "retouch",
        ].includes(s.op),
    );
    const large =
      original.width * original.height > 1500000 ||
      latest?.details.some((d) => d.w * d.h > 1500000);
    return heavy || large || steps.length > 8 ? 3 : 6;
  }
  function variable(id = "variable") {
    return numeric().find((p) => p.key === $(id).value);
  }
  function clearTrials() {
    cancel();
    resetTable();
    $("variants").replaceChildren();
    $("feedback").textContent = "";
  }
  function suggest(p, input, count) {
    const index = Math.round((params[p.key] - p.min) / p.step);
    const max = Math.floor((p.max - p.min) / p.step + 1e-7);
    const step = Math.max(1, Math.round(max / 12)),
      n = Math.min(count, max + 1);
    const start = Math.max(0, Math.min(max - (n - 1) * step, index - step));
    $(input).value = Array.from(
      { length: n },
      (_, i) => +(p.min + (start + i * step) * p.step).toFixed(6),
    ).join(", ");
  }
  function axisHint(p) {
    return `${p.label}：${p.min}–${p.max}，步长 ${p.step}，当前 ${params[p.key]}`;
  }
  function secondChanged() {
    clearTrials();
    const p = variable(),
      q = variable("variable2");
    $("values2").hidden = !q;
    if (q) suggest(q, "values2", 2);
    const limit = maxTrials();
    $("limits").textContent =
      axisHint(p) + (q
        ? `；${axisHint(q)}。每轴 2–3 个不同值，合计最多 ${limit} 组。`
        : `。输入 3–${limit} 个不同值，逗号分隔。` +
          (limit === 3 ? "当前计算量较大，仅支持单参数。" : ""));
  }
  function primaryChanged() {
    const p = variable(),
      second = $("variable2"),
      prior = second.value;
    second.replaceChildren(new Option("不启用", ""));
    if (maxTrials() >= 4) {
      for (const q of numeric())
        if (q.key !== p.key) second.add(new Option(q.label, q.key));
    }
    second.disabled = second.options.length === 1;
    if ([...second.options].some((o) => o.value === prior)) second.value = prior;
    suggest(p, "values", 3);
    secondChanged();
  }
  function showScan() {
    if (!enabled() || !numeric().length || !latest) return;
    switchMode("scan");
    $("boardHelp").textContent =
      "调整第 " + (selected + 1) + " 步「" + current.title +
      "」的数值参数，其他步骤不变。逐组全分辨率计算，展示" +
      (intermediate ? "当前步骤" : "最终结果") + "的缩略图。";
    const field = $("variable");
    field.replaceChildren();
    for (const p of numeric()) field.add(new Option(p.label, p.key));
    $("variable2").replaceChildren();
    primaryChanged();
  }
  function cancel() {
    runNo++;
    if (job) job.abort();
    job = null;
    $("startScan").disabled = false;
    $("stopScan").disabled = true;
  }
  function parseValues(p, input, min, max) {
    const fields = $(input)
      .value.trim()
      .split(/[，,;；\s]+/)
      .filter(Boolean);
    if (fields.length < min || fields.length > max)
      throw Error(p.label + "：请输入 " + min + "–" + max + " 个数值。");
    const values = fields.map((v) => {
      if (!/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(v))
        throw Error(p.label + "：请输入十进制数值，各值以逗号分隔。");
      const value = Number(v),
        idx = (value - p.min) / p.step;
      if (
        !Number.isFinite(value) ||
        value < p.min ||
        value > p.max ||
        Math.abs(idx - Math.round(idx)) > 1e-7
      )
        throw Error(p.label + "：" + v + " 超出范围或不符合步长 " + p.step);
      return +(p.min + Math.round(idx) * p.step).toFixed(6);
    });
    if (new Set(values).size !== values.length)
      throw Error(p.label + "：请使用互不相同的取值。");
    return values;
  }
  async function sweep() {
    cancel();
    resetTable();
    const id = runNo,
      rev = revision,
      p = variable(),
      q = variable("variable2");
    const container = $("variants");
    container.replaceChildren();
    const feedback = $("feedback");
    let combos, axisValues;
    try {
      const xs = parseValues(p, "values", q ? 2 : 3, q ? 3 : maxTrials());
      const ys = q ? parseValues(q, "values2", 2, 3) : [null];
      axisValues = [xs, ys];
      if (xs.length * ys.length > maxTrials())
        throw Error("本次最多比较 " + maxTrials() + " 组，请减少某一轴的取值。");
      combos = xs.flatMap((x) =>
        ys.map((y) => q ? [[p, x], [q, y]] : [[p, x]]),
      );
    } catch (e) {
      feedback.textContent = e.message;
      return;
    }
    const base = snapshot();
    scanRun = {
      revision: rev,
      axisValues,
      scanStep: base.selected + 1,
      scanOp: base.steps[base.selected].op,
      axes: [p, q].filter(Boolean).map((axis) => axis.key),
      baseRecipe: { version: 1, steps: base.steps },
      previewStep: base.intermediate ? base.selected + 1 : null,
      planned: combos.length,
      status: "running",
      metrics: new Map(),
      rows: [],
    };
    const controller = (job = new AbortController());
    $("startScan").disabled = true;
    $("stopScan").disabled = false;
    const currentRun = () =>
      id === runNo && rev === revision && board.open && mode === "scan";
    let good = 0;
    for (const [i, combo] of combos.entries()) {
      if (!currentRun()) return;
      const state = structuredClone(base);
      for (const [axis, value] of combo)
        state.steps[state.selected].params[axis.key] = value;
      const parameters = Object.fromEntries(combo.map(([axis, value]) => [axis.key, value]));
      let ms = null;
      const title = combo.map(([axis, v]) => `${axis.label} = ${v}`).join(" · ");
      feedback.textContent =
        "计算 " + (i + 1) + " / " + combos.length + " · " + title;
      try {
        const data = await request(
          "render",
          JSON.stringify({
            token,
            template: templateAsset?.token,
            recipe: { version: 1, steps: state.steps },
            preview: state.intermediate ? state.selected : -1,
            thumbnail: true,
            scanFocus: state.selected,
          }),
          controller.signal,
        );
        if (!currentRun()) return;
        ms = data.ms;
        if (data.warning) throw Error(data.warning);
        const trial = buildRecord(state, data, data.image.url, title);
        collectMetrics(trial.measurements);
        const el = card(trial, "trial");
        const row = { parameters, status: "ok", ms, measurements: trial.measurements };
        scanRun.rows.push(row);
        trialCards.set(row, el);
        container.append(el);
        showMetric();
        good++;
      } catch (e) {
        if (!currentRun()) return;
        const row = { parameters, status: "error", ms, measurements: [], error: e.message };
        scanRun.rows.push(row);
        const failed = node("section", "");
        failed.className = "variant failed";
        failed.append(node("h3", title), node("p", e.message));
        trialCards.set(row, failed);
        container.append(failed);
      }
    }
    if (currentRun()) {
      scanRun.status = "complete";
      showHeatmap();
      showRanking();
      enableExports(true);
      feedback.textContent =
        "已完成 · " +
        good +
        " / " +
        combos.length +
        " 组有效。应用后重新计算完整预览。";
      cancel();
    }
  }
  $("variable").onchange = primaryChanged;
  $("variable2").onchange = secondChanged;
  $("values").oninput = $("values2").oninput = clearTrials;
  $("startScan").onclick = sweep;
  $("stopScan").onclick = () => {
    cancel();
    if (scanRun) {
      scanRun.status = "stopped";
      showHeatmap();
      showRanking();
      enableExports(true, scanRun.rows.length > 0);
    }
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
      resetTable();
      $("variants").replaceChildren();
    }
  };
  $("clearPins").onclick = () => {
    pins = [];
    showPins();
  };
  return { initialize, invalidate, accept };
})();
