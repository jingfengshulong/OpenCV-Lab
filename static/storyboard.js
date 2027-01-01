"use strict";
(() => {
  const dialog = $("storyboard"), status = $("storyStatus"), grid = $("storyFrames"), save = $("saveStory");
  let pending, sheet;
  function cancel() {
    pending?.abort();
    pending = sheet = null;
    save.disabled = true;
    grid.replaceChildren();
    status.textContent = "";
  }
  function invalidate() {
    cancel();
    if (dialog.open) dialog.close();
  }
  dialog.addEventListener("close", () => { if (!dialog.open) cancel(); });
  $("closeStory").onclick = invalidate;
  window.labStoryboard = { invalidate };

  save.onclick = async () => {
    const snap = sheet;
    if (!snap?.active() || save.disabled) return;
    save.disabled = true;
    try {
      const canvas = labContactSheet({ ...snap, heading: "OpenCV Lab · 步骤总览" });
      const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
      if (sheet !== snap || !snap.active()) return;
      if (!blob) throw Error("浏览器未能编码 PNG");
      const url = URL.createObjectURL(blob);
      try { download("opencv-storyboard.png", url); }
      finally { setTimeout(() => URL.revokeObjectURL(url), 5000); }
    } catch (e) {
      if (sheet === snap && snap.active()) status.textContent = "未导出总览：" + e.message;
    } finally {
      if (sheet === snap && snap.active()) save.disabled = false;
    }
  };

  $("openStory").onclick = async () => {
    cancel();
    const ctl = new AbortController(), rev = revision;
    pending = ctl;
    const active = () => pending === ctl && dialog.open && revision === rev;
    status.textContent = "正在计算各步输出…";
    dialog.showModal();
    try {
      const data = await request("step-previews", JSON.stringify({
        token, template: templateAsset?.token, recipe: recipe(),
      }), ctl.signal);
      if (!active()) return;
      const rows = [];
      for (let n = 0; n <= steps.length; n++) {
        const step = steps[n - 1];
        const title = step ? n + " · " + ops.find(o => o.id === step.op).title : "原图";
        const image = data.images[data.frames[n]];
        const card = node(step && image ? "button" : "div", "");
        card.append(node("strong", title));
        if (image) {
          const img = new Image();
          img.src = image.thumbnail.url;
          img.alt = title + "缩略图";
          const state = step && !step.enabled ? "已禁用，沿用上一步" : "";
          const meta = image.width + "×" + image.height + " · " + image.thumbnail.type;
          card.append(img, node("small", [state, meta].filter(Boolean).join(" · ")));
          rows.push({ title, state, meta, img, w: image.width, h: image.height });
          if (step) card.onclick = () => {
            if (!active()) return;
            invalidate();
            intermediate = true;
            select(n - 1);
          };
        } else {
          const state = n === data.frames.length ? "此步失败" : "未执行";
          card.append(node("small", state));
          rows.push({ title, state });
        }
        grid.append(card);
      }
      const summary = data.warning ? "部分结果 · 第 " + data.frames.length + " 步失败" :
        (steps.length ? "共 " + steps.length + " 步 · 已完成整条流水线。" : "配方为空，仅显示原图。");
      status.textContent = data.warning || summary;
      await Promise.all(rows.filter(row => row.img).map(row => row.img.decode()));
      if (!active()) return;
      sheet = { rows, active, summary, partial: Boolean(data.warning) };
      save.disabled = false;
    } catch (e) {
      if (active()) status.textContent = "无法生成总览：" + e.message;
    }
  };
})();
