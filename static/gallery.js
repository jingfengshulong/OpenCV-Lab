"use strict";
// 每页按顺序加载，切换时仅允许在途请求结束，随后直接取最新一页。
window.gallerySetup = (data) => {
  const config = data.gallery,
    dialog = $("gallery"),
    grid = $("galleryGrid");
  const size = 6,
    byId = new Map(ops.map((o) => [o.id, o]));
  let page = 0,
    group = "",
    generation = 0,
    delay,
    queued = null,
    busy = false;
  const sampleName = (key) => data.examples.find((e) => e.key === key).title;
  const paramsFor = (entry) => ({
    ...defaults(byId.get(entry.op)),
    ...entry.changes,
  });
  const action = (label, fn) => {
    const b = node("button", label);
    b.onclick = fn;
    return b;
  };
  const cardIds = () => (group ? config.groups[group] : ops.map((o) => o.id));
  const showBefore = () => grid.classList.contains("showBefore");
  const formatParams = (entry) => {
    const params = paramsFor(entry);
    return (
      Object.entries(params)
        .map(([k, v]) => k + "=" + (k === "marks" ? v.length + " 笔" : k === "calibration" ? v.input_wh.join("×") + " 合成示例" : v))
        .join(" · ") || "无参数"
    );
  };
  async function openExample(id) {
    const entry = Object.hasOwn(config.cards, id) ? config.cards[id] : null;
    if (!entry) return;
    const rev = revision;
    try {
      const src = await request(
        "recall",
        JSON.stringify({ token: entry.source }),
      );
      const patch = entry.ref
        ? await request(
            "recall",
            JSON.stringify({ token: entry.ref, kind: "template" }),
          )
        : null;
      if (rev !== revision) return;
      templateSeq++;
      importing++;
      loading++;
      templateAsset = patch
        ? { ...patch, name: config.refs[entry.ref] + ".png" }
        : null;
      showTemplate();
      steps = [{ op: entry.op, enabled: true, params: paramsFor(entry) }];
      intermediate = false;
      select(0);
      useImage(src, sampleName(entry.source) + ".png");
      undoStack = [];
      redoStack = [];
      previous = snapshot();
      $("undo").disabled = $("redo").disabled = true;
      history.replaceState(null, "", location.pathname);
    } catch (e) {
      notice("推荐样例未载入 · " + e.message);
    }
  }
  function append(entry) {
    if (steps.length >= 16) return;
    dialog.close();
    steps.push({ op: entry.op, enabled: true, params: paramsFor(entry) });
    select(steps.length - 1);
  }
  function tile(id) {
    const entry = config.cards[id],
      o = byId.get(entry.op);
    const card = node("article", "");
    card.className = "galleryCard";
    card.dataset.card = id;
    const visual = node("div", "");
    visual.className = "galleryPic";
    const state = node("span", "等待计算…");
    visual.append(state);
    const title = node("div", "");
    title.className = "galleryCaption";
    title.append(
      node("strong", o.title),
      node("span", Object.values(entry.changes).join(" ") || "默认"),
      favoriteButton(o),
    );
    const meta = node("small", o.cat + " · " + o.source + " → " + o.out);
    const tags = [
      o.external
        ? o.id === "mask_logic"
          ? "需要同尺寸参考掩码"
          : "需要第二图"
        : "单图",
      o.paint ? "内置标注，可编辑" : "",
    ].filter(Boolean);
    const fn = node("a", o.fn + " ↗");
    fn.href = o.doc;
    fn.target = "_blank";
    fn.rel = "noopener noreferrer";
    fn.title = "OpenCV 官方文档（联网）";
    const effect = node("p", o.desc);
    effect.title = o.desc;
    const details = node("details", "");
    details.append(node("summary", formatParams(entry)));
    for (const p of o.params) {
      const limits = p.options
        ? p.options.join(" / ")
        : p.kind === "calibration" ? "原尺寸 K/D" : p.kind
          ? "按比例保存坐标"
          : p.min + "–" + p.max + "，步长 " + p.step;
      details.append(
        node("p", p.key + " · " + p.label + " · " + limits + "。" + p.hint),
      );
    }
    const code = node("code", o.calls[0] || o.fn);
    details.append(code);
    const actions = node("div", "");
    actions.className = "bar";
    const link = node("a", "另开样例 ↗");
    link.href = "/?demo=" + encodeURIComponent(id);
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.title = "新标签页使用推荐样图和卡片参数，按原尺寸计算";
    const active = steps.filter((s) => s.enabled).at(-1);
    const terminal = active && terminalOutput(byId.get(active.op), active.params);
    const add = action(
      steps.length >= 16
        ? "已满 16 步"
        : terminal
          ? "末步受限"
          : "＋ 追加到末尾",
      () => append(entry),
    );
    add.disabled = steps.length >= 16 || !!terminal;
    add.title = terminal
      ? "请先禁用末步标记、透明或叠加输出"
      : "沿用工作区原图、参考图和先前步骤";
    actions.append(link, node("span", ""), add);
    const caption = node("div", "");
    caption.className = "galleryInfo";
    const label = node("small", tags.join(" · "));
    label.className = "galleryTag";
    const line = node("div", "");
    line.className = "bar";
    line.append(fn, label);
    caption.append(title, line, effect, meta, details, actions);
    card.append(visual, caption);
    grid.append(card);
    return { id, state, visual };
  }
  async function drain() {
    if (busy) return;
    busy = true;
    try {
      while (queued) {
        const job = queued;
        queued = null;
        let count = 0,
          failed = 0;
        for (const { id, state, visual } of job.tiles) {
          if (generation !== job.generation || !dialog.open) break;
          state.textContent = "正在计算…";
          try {
            const body = { card: id, source: job.source };
            if (job.source === "current") {
              body.token = job.token;
              body.template = job.ref;
            }
            const result = await request("gallery", JSON.stringify(body));
            if (generation !== job.generation || !dialog.open) break;
            const before = new Image(),
              after = new Image();
            before.src = result.input.url;
            after.src = result.image.url;
            before.alt = "缩小后的输入";
            after.alt = "真实算子输出";
            before.className = "galleryInput";
            after.className = "galleryOutput";
            const trialSize = config.cards[id].op === "calibrated_lens"
              ? result.original.join("×") : result.input.width + "×" + result.input.height;
            const info = node(
              "span",
              result.source +
                " · " +
                trialSize +
                " → " +
                result.output.join("×") +
                " " +
                result.image.type,
            );
            info.className = "galleryDims";
            info.title =
              "原图 " + result.original.join("×") + " · 试算输入 → 试算输出";
            visual.replaceChildren(before, after, info);
            if (result.reference) {
              const ref = node(
                "span",
                "+ " + result.reference + " " + result.refSize.join("×"),
              );
              ref.className = "galleryRef";
              visual.append(ref);
            }
          } catch (e) {
            if (generation !== job.generation || !dialog.open) break;
            failed++;
            state.textContent = e.message + " 可另开样例。";
            state.className = "galleryError";
          }
          count++;
          $("galleryStatus").textContent =
            "本页 " +
            count +
            " / " +
            job.tiles.length +
            " 已处理" +
            (failed ? " · " + failed + " 项未生成" : "");
        }
      }
    } finally {
      busy = false;
    }
  }
  function refresh(reset = true) {
    if (reset) page = 0;
    const id = ++generation;
    clearTimeout(delay);
    queued = null;
    const matches = labOperatorSearch.compile($("galleryQuery").value),
      category = $("galleryCategory").value,
      source = $("gallerySource").value;
    const ids = cardIds().filter((key) => {
      const entry = config.cards[key],
        o = byId.get(entry.op);
      return (
        (!$("galleryFavoritesOnly").checked || favoriteOps.has(entry.op)) &&
        (!category || category === o.cat) &&
        matches(o, formatParams(entry))
      );
    });
    const pages = Math.max(1, Math.ceil(ids.length / size));
    page = Math.min(page, pages - 1);
    $("galleryCount").textContent =
      ids.length + (group ? " 张对照" : " 个算子");
    $("galleryPage").textContent = page + 1 + " / " + pages;
    $("galleryPrev").disabled = !page;
    $("galleryNext").disabled = page + 1 >= pages;
    for (const b of $("galleryGroups").children)
      b.setAttribute("aria-pressed", String(b.dataset.group === group));
    $("galleryNote").textContent =
      (source === "current" ? "仅本机按页试算当前原图。" : "每页最多 6 张。") +
      "先缩至长边 ≤ " +
      config.limit +
      " px 再计算，像素参数效果可能随分辨率改变。追加沿用现有流程，另开样例使用推荐图。";
    grid.replaceChildren();
    $("galleryScroll").scrollTop = 0;
    const tiles = ids.slice(page * size, (page + 1) * size).map(tile);
    $("galleryStatus").textContent = tiles.length
      ? "本页等待计算"
      : $("galleryFavoritesOnly").checked
        ? (favoriteOps.size ? "当前筛选下没有收藏的算子。" : "还没有收藏。取消“只看收藏”，点击卡片上的 ☆。")
        : "没有匹配项，请换关键词或分类。";
    if (!tiles.length) return;
    delay = setTimeout(() => {
      if (id !== generation || !dialog.open) return;
      queued = {
        source,
        tiles,
        generation: id,
        token,
        ref: templateAsset?.token,
      };
      drain();
    }, 160);
  }
  for (const cat of new Set(ops.map((o) => o.cat)))
    $("galleryCategory").add(new Option(cat, cat));
  for (const item of data.examples)
    $("gallerySource").add(new Option(item.title, item.key));
  for (const key of ["", ...Object.keys(config.groups)]) {
    const b = action(key || "全部", () => {
      group = key;
      $("galleryQuery").value = $("galleryCategory").value = "";
      refresh();
    });
    b.dataset.group = key;
    $("galleryGroups").append(b);
  }
  window.galleryFavoritesChanged = (star) => {
    if (!dialog.open) return;
    if (!$("galleryFavoritesOnly").checked) {
      grid.querySelectorAll(".op-favorite").forEach(paintFavorite);
      return;
    }
    const index = [...grid.querySelectorAll(".op-favorite")].indexOf(star);
    refresh(false);
    if (index >= 0) {
      const stars = grid.querySelectorAll(".op-favorite");
      (stars[Math.min(index, stars.length - 1)] || $("galleryFavoritesOnly")).focus();
    }
  };
  $("galleryOpen").disabled = false;
  $("galleryOpen").onclick = () => {
    group = "";
    $("galleryQuery").value = $("search").value;
    $("galleryCategory").value = $("filter").value;
    $("gallerySource").value = "recommended";
    $("galleryFavoritesOnly").checked = $("favoritesOnly").checked;
    grid.classList.remove("showBefore");
    $("galleryBefore").textContent = "对照原图";
    $("galleryBefore").setAttribute("aria-pressed", "false");
    dialog.showModal();
    refresh();
  };
  $("galleryExit").onclick = () => dialog.close();
  dialog.onclose = () => {
    generation++;
    queued = null;
    clearTimeout(delay);
    grid.replaceChildren();
  };
  $("galleryFavoritesOnly").onchange =
    $("galleryQuery").oninput =
    $("gallerySource").onchange =
    $("galleryCategory").onchange =
      () => refresh();
  $("galleryBefore").onclick = () => {
    grid.classList.toggle("showBefore");
    $("galleryBefore").textContent = showBefore() ? "查看效果" : "对照原图";
    $("galleryBefore").setAttribute("aria-pressed", String(showBefore()));
  };
  $("galleryPrev").onclick = () => {
    page--;
    refresh(false);
  };
  $("galleryNext").onclick = () => {
    page++;
    refresh(false);
  };
  const demo = new URLSearchParams(location.search).get("demo");
  if (demo) openExample(demo);
};
