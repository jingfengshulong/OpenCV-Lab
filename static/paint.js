"use strict";
// 画布只预览笔迹。最终像素始终由本机 cv2 生成。
(() => {
  const modal = $("paintDialog"),
    pad = $("paintPad"),
    ctx = pad.getContext("2d");
  const layer = document.createElement("canvas"),
    ink = layer.getContext("2d");
  const colors = ["#ff6558", "#20e4aa", "#ffa945", "#518dff"];
  const buttons = [...$("classes").querySelectorAll("button")];
  let s;
  const copy = structuredClone;
  const px = ([x, y]) => [
    Math.round((x * (pad.width - 1)) / 10000) + 0.5,
    Math.round((y * (pad.height - 1)) / 10000) + 0.5,
  ];
  function coord(e) {
    const b = pad.getBoundingClientRect();
    return [
      [e.clientX - b.left, b.width, pad.width],
      [e.clientY - b.top, b.height, pad.height],
    ].map(([v, d, n]) =>
      Math.round(
        (10000 * Math.min(n - 1, Math.max(0, Math.floor((v * n) / d)))) /
          Math.max(1, n - 1),
      ),
    );
  }
  function path([c, r, points], draft = false) {
    if (!points.length) return;
    ink.strokeStyle = ink.fillStyle = colors[c];
    ink.lineCap = ink.lineJoin = "round";
    ink.lineWidth = r ? 2 * r : 2;
    ink.beginPath();
    ink.moveTo(...px(points[0]));
    for (const p of points.slice(1)) ink.lineTo(...px(p));
    if (!r && !draft) {
      ink.closePath();
      ink.fill();
    } else if (r && points.length === 1) {
      ink.arc(...px(points[0]), r, 0, 2 * Math.PI);
      ink.fill();
    } else ink.stroke();
    if (!r && (draft || s.tool === "vertex")) {
      ink.fillStyle = "white";
      ink.lineWidth = 2;
      for (const p of points) {
        ink.beginPath();
        ink.arc(...px(p), 5, 0, 2 * Math.PI);
        ink.fill();
        ink.stroke();
      }
    }
  }
  function draw() {
    if (!s) return;
    ctx.drawImage(s.img, 0, 0);
    if (s.overlay) {
      ctx.drawImage(s.overlay, 0, 0);
      return;
    }
    ink.clearRect(0, 0, pad.width, pad.height);
    s.marks.forEach((m) => path(m));
    path([s.cls, 0, s.draft], true);
    ctx.globalAlpha = 0.59;
    ctx.drawImage(layer, 0, 0);
    ctx.globalAlpha = 1;
    $("closePoly").disabled = s.draft.length < 3;
    $("applyPaint").disabled = $("trialMask").disabled =
      !!s.draft.length || !!s.drag;
    $("undoPaint").disabled = !s.history.length && !s.draft.length;
    $("redoPaint").disabled = !s.redo.length || !!s.draft.length;
    $("strokeCount").textContent =
      s.marks.length + " / 100 笔 · " + count() + " / 1800 点";
    $("trialMask").textContent = "计算并叠加实际掩码";
  }
  function count() {
    return s.marks.reduce((n, m) => n + m[2].length, 0) + s.draft.length;
  }
  function message(v = "") {
    $("paintStatus").textContent = v;
  }
  function change() {
    s.seq++;
    s.overlay = null;
    message();
    $("trialMask").disabled = false;
  }
  function remember() {
    change();
    s.history.push(copy(s.marks));
    if (s.history.length > 40) s.history.shift();
    s.redo = [];
  }
  function tool(value) {
    if (s.draft.length || s.drag)
      return message("请先闭合多边形，或撤销待定顶点。");
    change();
    s.tool = value;
    for (const k of ["poly", "brush", "vertex"])
      $(k).classList.toggle("chosen", k === value);
    $("brushSize").disabled = value !== "brush";
    $("paintHelp").textContent =
      {
        poly: "依次单击至少三点，再点闭合。",
        brush: "拖动画笔。后画的笔迹覆盖先前类别。",
        vertex: "拖动多边形的白色顶点修改边界。",
      }[value] +
      (current.id === "seed_cut"
        ? " 未标区为可能背景。"
        : current.id === "seed_water"
          ? " 未标区为未知。"
          : " 未标区不选中。");
    draw();
  }
  function choose(c) {
    if (s.drag || s.draft.length) return message("请先完成当前笔画或多边形。");
    change();
    s.cls = c;
    buttons.forEach((b) =>
      b.classList.toggle("chosen", Number(b.dataset.id) === c),
    );
    draw();
  }
  $("brushSize").oninput = () => {
    $("radiusPx").textContent = $("brushSize").value + " px";
  };
  buttons.forEach((b) => {
    b.style.setProperty("--pigment", colors[Number(b.dataset.id)]);
    b.onclick = () => choose(Number(b.dataset.id));
  });
  for (const k of ["poly", "brush", "vertex"]) $(k).onclick = () => tool(k);
  pad.onpointerdown = (e) => {
    if (!s || s.drag || !e.isPrimary || e.button !== 0) return;
    if (s.overlay) {
      change();
      draw();
      return;
    }
    const p = coord(e);
    if (s.tool !== "vertex" && (s.marks.length >= 100 || count() >= 1800))
      return message("达到标注上限，请撤销或清空。");
    if (s.tool === "poly") {
      change();
      s.draft.push(p);
      draw();
      return;
    }
    if (s.tool === "vertex") {
      const scale = pad.width / pad.getBoundingClientRect().width;
      let nearest = 16 * scale,
        hit;
      s.marks.forEach(([, r, pts], i) => {
        if (!r)
          pts.forEach((v, j) => {
            const a = px(v),
              b = px(p),
              d = Math.hypot(a[0] - b[0], a[1] - b[1]);
            if (d <= nearest) {
              hit = { i, j };
              nearest = d;
            }
          });
      });
      if (!hit) return message("请从多边形顶点开始拖动。");
      remember();
      s.drag = hit;
    } else {
      remember();
      s.drag = { i: s.marks.length };
      s.marks.push([s.cls, Number($("brushSize").value), [p]]);
    }
    s.drag.id = e.pointerId;
    pad.setPointerCapture(e.pointerId);
    draw();
  };
  function move(e, finish) {
    if (!s?.drag || e.pointerId !== s.drag.id) return;
    const { i, j } = s.drag,
      p = coord(e),
      pts = s.marks[i][2];
    if (j !== undefined) pts[j] = p;
    else {
      const a = px(pts.at(-1)),
        b = px(p);
      const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (count() >= 1800) message("已达到 1800 点，后续笔迹未记录。");
      else if (d >= (finish ? 1 : Math.max(2, s.marks[i][1] / 3))) pts.push(p);
    }
    if (finish) s.drag = null;
    draw();
  }
  pad.onpointermove = (e) => move(e, false);
  pad.onpointerup = (e) => move(e, true);
  pad.onpointercancel = () => {
    if (s) {
      s.drag = null;
      draw();
    }
  };
  $("closePoly").onclick = () => {
    if (s.draft.length < 3) return;
    remember();
    s.marks.push([s.cls, 0, s.draft]);
    s.draft = [];
    draw();
  };
  $("clearPaint").onclick = () => {
    remember();
    s.marks = [];
    s.draft = [];
    s.drag = null;
    draw();
  };
  $("undoPaint").onclick = () => {
    change();
    if (s.draft.length) s.draft.pop();
    else if (s.history.length) {
      s.redo.push(s.marks);
      s.marks = s.history.pop();
    }
    draw();
  };
  $("redoPaint").onclick = () => {
    if (s.redo.length) {
      change();
      s.history.push(s.marks);
      s.marks = s.redo.pop();
      draw();
    }
  };
  $("cancelPaint").onclick = () => modal.close();
  modal.onclose = () => {
    s = null;
    pad.width = pad.height = layer.width = layer.height = 1;
  };
  async function requestStep(list, focus = -1) {
    return request(
      "render",
      JSON.stringify({
        token,
        template: templateAsset?.token,
        recipe: { version: 1, steps: list },
        focus,
      }),
    );
  }
  $("drawMarks").onclick = async () => {
    const rev = revision;
    $("drawMarks").disabled = true;
    try {
      const src =
        selected === 0
          ? original
          : (await requestStep(steps.slice(0, selected))).image;
      const img = new Image();
      img.src = src.url;
      await img.decode();
      if (rev !== revision) return;
      if (
        src.width * src.height >
        (current.id === "seed_cut" ? 1000000 : 1500000)
      )
        throw Error("请先将本步输入缩小到标注像素上限以内");
      if (src.type === "BGRA")
        throw Error("请先将上游透明输出改成二值或前景黑底");
      s = {
        img,
        rev,
        seq: 0,
        marks: copy(params.marks),
        history: [],
        redo: [],
        draft: [],
        cls: 1,
      };
      pad.width = layer.width = src.width;
      pad.height = layer.height = src.height;
      $("paintTitle").textContent =
        current.title + " · 第 " + (selected + 1) + " 步输入";
      $("paintSize").textContent = src.width + " × " + src.height + " px";
      buttons.forEach((b) => {
        b.hidden = Number(b.dataset.id) > 1 && current.id !== "seed_cut";
      });
      $("brushSize").oninput();
      modal.showModal();
      choose(1);
      tool("brush");
    } catch (err) {
      if (rev === revision) notice(err.message);
    } finally {
      $("drawMarks").disabled = false;
    }
  };
  function draftSteps() {
    if (s.rev !== revision) throw Error("输入已更新，请取消后重新打开。");
    const list = copy(steps);
    list[selected].params.marks = s.marks;
    if (new Blob([JSON.stringify({ version: 1, steps: list })]).size > 60000)
      throw Error("配方过大，请减少笔画或步骤。");
    return list;
  }
  $("trialMask").onclick = async () => {
    if (s.overlay) {
      change();
      draw();
      return;
    }
    const active = s,
      id = ++s.seq;
    $("trialMask").disabled = true;
    message("正在计算实际掩码…");
    try {
      const list = draftSteps().slice(0, selected + 1);
      list[selected].enabled = true;
      if ("output" in list[selected].params)
        list[selected].params.output = "二值掩码";
      const data = await requestStep(list, selected);
      const img = new Image();
      img.src = data.mask.url;
      await img.decode();
      if (s !== active || id !== s.seq) return;
      const overlay = document.createElement("canvas");
      overlay.width = pad.width;
      overlay.height = pad.height;
      const c = overlay.getContext("2d");
      c.drawImage(img, 0, 0);
      const pixels = c.getImageData(0, 0, pad.width, pad.height),
        buf = pixels.data;
      for (let i = 0; i < buf.length; i += 4) {
        buf[i + 3] = buf[i] ? 135 : 0;
        buf[i] = 14;
        buf[i + 1] = 220;
        buf[i + 2] = 173;
      }
      c.putImageData(pixels, 0, 0);
      s.overlay = overlay;
      draw();
      $("trialMask").textContent = "返回编辑笔迹";
      message(
        "青色为实际掩码 · " +
          data.details[selected].report.mask_pixels +
          " 像素。点击画布可返回编辑。",
      );
    } catch (e) {
      if (s === active && id === s.seq) message(e.message);
    } finally {
      if (s === active && id === s.seq) $("trialMask").disabled = false;
    }
  };
  $("applyPaint").onclick = () => {
    try {
      const list = draftSteps();
      params.marks = list[selected].params.marks;
      modal.close();
      select(selected);
    } catch (e) {
      message(e.message);
    }
  };
})();
