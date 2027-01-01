"use strict";
(() => {
  const dialog = $("frequencyPicker"), stage = $("freqStage");
  const marker = (paired) => {
    const mark = document.createElement("span");
    mark.className = "frequency-marker" + (paired ? " paired" : "");
    mark.setAttribute("aria-hidden", "true");
    mark.hidden = true;
    return mark;
  };
  const active = marker(false), paired = marker(true);
  const mod = (v, n) => ((v % n) + n) % n;
  let session = null;

  function fresh(s) {
    return s && session === s && dialog.open && revision === s.rev &&
      steps[selected] === s.step && s.step.op === "notch_reject";
  }

  // fftshift puts DC at floor(n/2), even on an odd grid. Negate modulo n:
  // an even-axis Nyquist bin is its own partner along that axis.
  function locate(x, y, w, h) {
    const cx = Math.floor(w / 2), cy = Math.floor(h / 2);
    const dx = x - cx, dy = y - cy;
    const px = mod(cx - dx, w), py = mod(cy - dy, h);
    const kx = Math.abs(dx);
    let ky = dx < 0 ? -dy : dy;
    // Tie-break so either member of the conjugate pair yields the same recipe.
    if (px === x || py === y) ky = Math.abs(ky);
    return {x, y, px, py, kx, ky};
  }

  function draw() {
    const s = session;
    if (!fresh(s) || !s.point) return;
    const {x, y, px, py} = s.point, img = s.image;
    const rect = img.getBoundingClientRect(), base = stage.getBoundingClientRect();
    for (const [mark, a, b] of [[active, x, y], [paired, px, py]]) {
      mark.style.left = (rect.left - base.left + stage.scrollLeft +
        (a + 0.5) * rect.width / img.naturalWidth) + "px";
      mark.style.top = (rect.top - base.top + stage.scrollTop +
        (b + 0.5) * rect.height / img.naturalHeight) + "px";
      mark.hidden = mark === paired && x === px && y === py;
    }
  }
  new ResizeObserver(draw).observe(stage);

  function choose(s, x, y) {
    if (!fresh(s) || !s.image) return;
    const {naturalWidth: w, naturalHeight: h} = s.image;
    s.point = locate(Math.max(0, Math.min(w - 1, x)), Math.max(0, Math.min(h - 1, y)), w, h);
    const {kx, ky} = s.point;
    const dc = kx === 0 && ky === 0;
    $("freqApply").disabled = dc;
    $("freqReadout").textContent = dc ? "中心是直流分量，请另选亮峰。" : "水平 kx = " + kx + "，垂直 ky = " + ky;
    draw();
  }

  $("pickFrequency").onclick = async () => {
    if (current?.id !== "notch_reject" || !original || dialog.open) return;
    const s = {step: steps[selected], rev: revision, controller: new AbortController()};
    session = s;
    $("freqTitle").textContent = "选取频率峰 · 第 " + (selected + 1) + " 步输入";
    stage.replaceChildren();
    stage.classList.remove("actualSize");
    active.hidden = paired.hidden = true;
    $("freqScale").setAttribute("aria-pressed", "false");
    $("freqScale").disabled = $("freqApply").disabled = true;
    $("freqReadout").textContent = "正在计算本步输入的频谱…";
    dialog.showModal();
    try {
      const limit = "本步输入超过 1,048,576 像素，请先缩小图像";
      if (selected === 0 && original.width * original.height > 1048576) throw Error(limit);
      const frame = await stepInput({op: "spectrum", enabled: true,
        params: {dc: "去除", window: "无"}}, s.controller.signal);
      if (!fresh(s)) return;
      if (frame.width * frame.height > 1048576) throw Error(limit);
      const img = new Image();
      img.src = frame.url;
      await img.decode();
      if (!fresh(s)) return;
      s.image = img;
      img.alt = "本步输入的居中灰度幅度谱";
      img.tabIndex = 0;
      img.setAttribute("aria-describedby", "freqHelp");
      img.onclick = ev => {
        const r = img.getBoundingClientRect();
        choose(s, Math.floor((ev.clientX - r.left) * img.naturalWidth / r.width),
          Math.floor((ev.clientY - r.top) * img.naturalHeight / r.height));
      };
      img.onkeydown = ev => {
        const dir = {ArrowRight:[1,0], ArrowLeft:[-1,0], ArrowUp:[0,-1], ArrowDown:[0,1]}[ev.key];
        if (!dir) return;
        ev.preventDefault();
        choose(s, (s.point?.x ?? Math.floor(img.naturalWidth / 2)) + dir[0],
          (s.point?.y ?? Math.floor(img.naturalHeight / 2)) + dir[1]);
        active.scrollIntoView({block: "nearest", inline: "nearest"});
      };
      stage.replaceChildren(img, paired, active);
      $("freqScale").disabled = false;
      $("freqReadout").textContent = img.naturalWidth + " × " + img.naturalHeight + " · 尚未选峰";
      img.focus();
    } catch (e) {
      if (fresh(s)) $("freqReadout").textContent = "无法生成频谱：" + e.message;
    }
  };
  $("freqScale").onclick = () => {
    if (!fresh(session) || !session.image) return;
    $("freqScale").setAttribute("aria-pressed", String(stage.classList.toggle("actualSize")));
    draw();
    session.image.focus();
  };
  $("freqCancel").onclick = () => dialog.close();
  $("freqApply").onclick = () => {
    const s = session;
    if (!fresh(s) || !s.point || (!s.point.kx && !s.point.ky)) return;
    for (const key of ["kx", "ky"]) {
      params[key] = $("field-" + key).value = $("slider-" + key).value = s.point[key];
    }
    dialog.close();
    schedule();
  };
  dialog.onclose = () => {
    if (dialog.open) return;
    session?.controller.abort();
    session = null;
    stage.replaceChildren();
  };
})();
