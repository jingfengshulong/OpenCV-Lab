"use strict";
// 全图分为一百万格，用整数刻度表示百分比，端点向上取整以便在服务端精确还原。
const UNIT = 1000000;
const pointNames = ["1 左上", "2 右上", "3 右下", "4 左下"];
const geo = $("geometry"),
  pad = $("geoCanvas");
let editor = null;
const bounded = (n, max) => Math.max(0, Math.min(max, n));
function rectangleEdges(params, w, h) {
  const tick = (n) => Math.round(n * 10000);
  const x = Math.floor((w * tick(params.x)) / UNIT);
  const y = Math.floor((h * tick(params.y)) / UNIT);
  return [
    [x, y],
    [
      Math.min(
        w,
        Math.max(
          x + 1,
          Math.floor((w * (tick(params.x) + tick(params.width))) / UNIT),
        ),
      ),
      Math.min(
        h,
        Math.max(
          y + 1,
          Math.floor((h * (tick(params.y) + tick(params.height))) / UNIT),
        ),
      ),
    ],
  ];
}
async function editSelection() {
  if (!current?.editor || !original) return;
  const rev = revision;
  $("editGeo").disabled = true;
  try {
    const input = await stepInput();
    if (rev !== revision) return;
    const image = new Image();
    image.src = input.url;
    await image.decode();
    if (rev !== revision) return;
    const w = image.naturalWidth,
      h = image.naturalHeight,
      quad = current.editor === "quad";
    const pts = quad
      ? pointNames.map((_, i) => [
          Math.round((params["x" + (i + 1)] * (w - 1)) / 100),
          Math.round((params["y" + (i + 1)] * (h - 1)) / 100),
        ])
      : rectangleEdges(params, w, h);
    editor = {
      image,
      w,
      h,
      quad,
      pts,
      initial: structuredClone(pts),
      history: [],
      rev,
      drag: null,
      next: 0,
    };
    $("geoTitle").textContent =
      current.title + " · 第 " + (selected + 1) + " 步输入";
    $("geoHelp").textContent = quad
      ? "按左上、右上、右下、左下依次点击四点，也可拖动编号。右侧可逐像素修改。"
      : "在图上拖出新矩形，或拖动任一角修正。右侧可逐像素修改。";
    $("geoSize").textContent =
      w + " × " + h + " px · " + (selected ? "上游处理结果" : "原图");
    $("geoOrigin").textContent =
      "左上为原点，X 向右，Y 向下。" +
      (quad ? "源点为像素中心。" : "右下为不含的边界。");
    geo.showModal();
    refreshGeo();
  } catch (e) {
    if (rev === revision) notice(e.message);
  } finally {
    $("editGeo").disabled = false;
  }
}
$("editGeo").onclick = editSelection;
geo.onclose = () => {
  editor = null;
  pad.width = 1;
  pad.height = 1;
};
$("geoCancel").onclick = () => geo.close();
function remember(points) {
  const e = editor;
  e.history.push({ pts: structuredClone(points), next: e.next });
  if (e.history.length > 50) e.history.shift();
}
$("geoUndo").onclick = () => {
  const e = editor,
    state = e.history.pop();
  if (state) {
    e.pts = state.pts;
    e.next = state.next;
    refreshGeo();
  }
};
$("geoReset").onclick = () => {
  const e = editor;
  remember(e.pts);
  e.pts = structuredClone(e.initial);
  e.next = 0;
  refreshGeo();
};
function cornersOf(e) {
  if (e.quad) return e.pts;
  const [[l, t], [r, b]] = e.pts;
  return [
    [l, t],
    [r, t],
    [r, b],
    [l, b],
  ];
}
function refreshGeo() {
  const e = editor;
  const box = $("geoNumbers");
  box.replaceChildren();
  e.pts.forEach((pt, i) => {
    const row = node("label", e.quad ? pointNames[i] : i ? "右下界" : "左上界");
    pt.forEach((v, k) => {
      const field = document.createElement("input");
      Object.assign(field, {
        type: "number",
        min: 0,
        max: (k ? e.h : e.w) - (e.quad ? 1 : 0),
        step: 1,
        value: v,
        required: true,
      });
      field.setAttribute(
        "aria-label",
        row.firstChild.textContent + (k ? " Y" : " X"),
      );
      field.oninput = () => {
        if (field.validity.valid) {
          remember(e.pts);
          e.pts[i][k] = field.valueAsNumber;
        }
        paintGeo();
      };
      row.append(field);
    });
    box.append(row);
  });
  paintGeo();
}
function paintGeo() {
  const e = editor;
  if (!e || !geo.open) return;
  const v = pad.parentElement;
  const s = Math.min((v.clientWidth - 24) / e.w, (v.clientHeight - 24) / e.h);
  const dw = Math.max(1, e.w * s),
    dh = Math.max(1, e.h * s);
  const dpr = Math.min(devicePixelRatio, 2);
  pad.style.width = dw + "px";
  pad.style.height = dh + "px";
  pad.width = Math.max(1, Math.round(dw * dpr));
  pad.height = Math.max(1, Math.round(dh * dpr));
  const ctx = pad.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.drawImage(e.image, 0, 0, dw, dh);
  const pts = cornersOf(e);
  const shift = e.quad ? 0.5 : 0;
  const path = pts.map(([x, y]) => [
    ((x + shift) * dw) / e.w,
    ((y + shift) * dh) / e.h,
  ]);
  ctx.beginPath();
  path.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.strokeStyle = "#58ffcd";
  ctx.lineWidth = 2.5;
  ctx.stroke();
  ctx.rect(0, 0, dw, dh);
  ctx.fillStyle = "#04152388";
  ctx.fill("evenodd");
  path.forEach(([x, y], i) => {
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.fillStyle = e.quad && e.next === i ? "#ffb854" : "#085d59";
    ctx.fill();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1.5;
    ctx.stroke();
    if (e.quad) {
      ctx.fillStyle = e.next === i ? "#1e3434" : "white";
      ctx.font = "bold 12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(i + 1, x, y + 4);
    }
  });
  const [[l, t], [r, b]] = e.pts;
  let problem = "";
  if ($("geoNumbers").querySelector(":invalid"))
    problem = "请输入范围内的整数像素坐标。";
  else if (e.quad) {
    if (
      !pts.every(([x, y], i) => {
        const [a, b] = pts[(i + 1) % 4],
          [c, d] = pts[(i + 2) % 4];
        return (a - x) * (d - y) - (b - y) * (c - x) > 0;
      })
    )
      problem = "源点须按顺时针排列且不能交叉或共线。";
  } else if (r <= l || b <= t) problem = "右下界须大于左上界。";
  else if (
    current.id === "grabcut" &&
    Math.min((r - l) * (b - t), e.w * e.h - (r - l) * (b - t)) < 5
  )
    problem = "框内、框外均需至少 5 个像素。";
  $("geoError").textContent = problem;
  if (e.quad) {
    let w = e.w, h = e.h;
    if (params.canvas === "指定尺寸") {
      w = params.out_w;
      h = params.out_h;
    } else if (params.canvas === "按边长估计") {
      const edges = pts.map(([x, y], i) => {
        const [u, v] = pts[(i + 1) % 4];
        return Math.hypot(u - x, v - y);
      });
      w = Math.max(2, 1 + Math.round(Math.max(edges[0], edges[2])));
      h = Math.max(2, 1 + Math.round(Math.max(edges[1], edges[3])));
    }
    $("geoOutput").textContent = (params.canvas === "按边长估计" ? "估计画布约 " : "目标画布 ") +
      w + " × " + h + " px · 下一点为 " + pointNames[e.next];
  } else {
    $("geoOutput").textContent = "选区 " + (r - l) + " × " + (b - t) + " px";
  }
  $("geoUndo").disabled = !e.history.length;
  $("geoApply").disabled = !!problem;
}
new ResizeObserver(paintGeo).observe(pad.parentElement);
function geoPoint(ev) {
  const e = editor,
    r = pad.getBoundingClientRect(),
    f = e.quad ? 0.5 : 0;
  return [
    bounded(
      Math.round(((ev.clientX - r.left) * e.w) / r.width - f),
      e.w - (e.quad ? 1 : 0),
    ),
    bounded(
      Math.round(((ev.clientY - r.top) * e.h) / r.height - f),
      e.h - (e.quad ? 1 : 0),
    ),
  ];
}
pad.onpointerdown = (ev) => {
  if (ev.button !== 0 || editor.drag) return;
  const e = editor,
    pt = geoPoint(ev),
    r = pad.getBoundingClientRect(),
    all = cornersOf(e);
  const distances = all.map(([x, y]) =>
    Math.hypot(((x - pt[0]) * r.width) / e.w, ((y - pt[1]) * r.height) / e.h),
  );
  const shortest = Math.min(...distances),
    hit = shortest < 14 ? distances.indexOf(shortest) : -1;
  e.drag = {
    id: ev.pointerId,
    pt,
    hit,
    old: structuredClone(e.pts),
    anchor: hit < 0 ? pt : all[(hit + 2) % 4],
  };
  pad.setPointerCapture(ev.pointerId);
};
function adjust(ev, done) {
  const e = editor,
    d = e?.drag;
  if (!d || ev.pointerId !== d.id) return;
  const [x, y] = geoPoint(ev),
    [a, b] = d.anchor;
  if (e.quad) e.pts[d.hit < 0 ? e.next : d.hit] = [x, y];
  else
    e.pts = [
      [Math.min(a, x), Math.min(b, y)],
      [Math.max(a, x), Math.max(b, y)],
    ];
  if (done) {
    if (!e.quad && (x === a || y === b)) e.pts = d.old;
    else {
      remember(d.old);
      if (e.quad && (d.hit < 0 || d.hit === e.next)) e.next = (e.next + 1) % 4;
    }
    e.drag = null;
  }
  refreshGeo();
}
pad.onpointermove = (ev) => adjust(ev, false);
pad.onpointerup = (ev) => adjust(ev, true);
pad.onpointercancel = () => {
  if (editor?.drag) {
    editor.pts = editor.drag.old;
    editor.drag = null;
    refreshGeo();
  }
};
$("geoApply").onclick = () => {
  const e = editor;
  if (e.rev !== revision) {
    geo.close();
    notice("输入已变化，请重新选取");
    return;
  }
  if (e.quad) {
    e.pts.forEach(([x, y], i) => {
      params["x" + (i + 1)] = Math.round((x * UNIT) / (e.w - 1)) / 10000;
      params["y" + (i + 1)] = Math.round((y * UNIT) / (e.h - 1)) / 10000;
    });
  } else {
    const [[l, t], [r, b]] = e.pts;
    const x = Math.ceil((l * UNIT) / e.w),
      y = Math.ceil((t * UNIT) / e.h);
    Object.assign(params, {
      x: x / 10000,
      y: y / 10000,
      width: (Math.ceil((r * UNIT) / e.w) - x) / 10000,
      height: (Math.ceil((b * UNIT) / e.h) - y) / 10000,
    });
  }
  geo.close();
  select(selected);
};
