"use strict";
(() => {
  const dialog = $("colorPicker");
  const stage = $("pickStage");
  const marker = document.createElement("span");
  marker.id = "pickMarker";
  marker.setAttribute("aria-hidden", "true");
  let session = null;

  function fresh(s) {
    return (
      s && session === s && dialog.open && s.rev === revision &&
      steps[selected] === s.step && s.step.op === "lab_key"
    );
  }

  function mark() {
    const s = session;
    if (!fresh(s) || !s.point || !s.image) return;
    const img = s.image;
    const rect = img.getBoundingClientRect();
    const base = stage.getBoundingClientRect();
    marker.style.left = (rect.left - base.left + stage.scrollLeft +
      (s.point.x + 0.5) * rect.width / img.naturalWidth) + "px";
    marker.style.top = (rect.top - base.top + stage.scrollTop +
      (s.point.y + 0.5) * rect.height / img.naturalHeight) + "px";
    marker.hidden = false;
  }
  new ResizeObserver(mark).observe(stage);

  function pick(s, u, v) {
    if (!fresh(s)) return;
    const p = samplePixel(s.image, u, v);
    if (!p) return;
    const {x, y, r, g, b, alpha} = p;
    // Canvas may lose hidden/premultiplied RGB when alpha is not opaque.
    s.point = p;
    mark();
    $("pickApply").disabled = alpha !== 255;
    $("pickChip").style.background = alpha === 255 ? "rgb(" + [r, g, b] + ")" : "";
    $("pickReadout").textContent = "(" + x + ", " + y + ") · " +
      (alpha === 255 ? "RGB " + [r, g, b].join(", ") : "此像素非完全不透明，请另选");
  }
  $("pickLab").onclick = async () => {
    if (!original || current?.id !== "lab_key" || dialog.open) return;
    const s = { rev: revision, step: steps[selected], point: null };
    session = s;
    $("pickTitle").textContent = "吸取目标色 · 第 " + (selected + 1) + " 步输入";
    stage.replaceChildren();
    marker.hidden = true;
    stage.classList.remove("actualSize");
    $("pickScale").setAttribute("aria-pressed", "false");
    $("pickScale").disabled = $("pickApply").disabled = true;
    $("pickChip").style.background = "";
    $("pickReadout").textContent = "正在读取本步输入图…";
    dialog.showModal();
    try {
      const input = await stepInput();
      if (!fresh(s)) return;
      const img = new Image();
      img.src = input.url;
      await img.decode();
      if (!fresh(s)) return;
      s.image = img;
      img.tabIndex = 0;
      img.alt = "第 " + (selected + 1) + " 步的输入图";
      img.setAttribute("aria-describedby", "pickHelp");
      img.onclick = (ev) => {
        const rect = img.getBoundingClientRect();
        pick(s, (ev.clientX - rect.left) / rect.width, (ev.clientY - rect.top) / rect.height);
      };
      img.onkeydown = (ev) => {
        const offsets = {ArrowLeft: [-1,0], ArrowRight: [1,0], ArrowUp: [0,-1], ArrowDown: [0,1]};
        const offset = offsets[ev.key];
        if (!offset) return;
        ev.preventDefault();
        const x = s.point ? s.point.x + offset[0] : Math.floor(img.naturalWidth / 2);
        const y = s.point ? s.point.y + offset[1] : Math.floor(img.naturalHeight / 2);
        pick(s, (x + 0.5) / img.naturalWidth, (y + 0.5) / img.naturalHeight);
        marker.scrollIntoView({block: "nearest", inline: "nearest"});
      };
      stage.replaceChildren(img, marker);
      $("pickReadout").textContent = img.naturalWidth + " × " + img.naturalHeight + " · 尚未取色";
      $("pickScale").disabled = false;
      img.focus();
    } catch (err) {
      if (fresh(s)) $("pickReadout").textContent = "无法读取本步输入：" + err.message;
    }
  };
  $("pickScale").onclick = () => {
    if (!fresh(session) || !session.image) return;
    const actual = stage.classList.toggle("actualSize");
    $("pickScale").setAttribute("aria-pressed", String(actual));
    mark();
    session.image.focus();
  };
  $("pickCancel").onclick = () => dialog.close();
  $("pickApply").onclick = () => {
    const s = session;
    if (!fresh(s) || s.point?.alpha !== 255) return;
    const {r, g, b} = s.point;
    dialog.close();
    for (const [key, value] of Object.entries({red: r, green: g, blue: b})) {
      params[key] = value;
      const field = $("field-" + key);
      field.value = field.parentElement.nextElementSibling.value = value;
    }
    schedule(); // All three components form a single undoable edit.
  };
  dialog.onclose = () => {
    if (dialog.open) return;
    session = null;
    stage.replaceChildren();
  };
})();
