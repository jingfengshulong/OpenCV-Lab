// A drag is a local draft. Only pointerup commits to recipe/history/render.
// Fixed x positions mirror tone_curve(); all 256 line vertices are rounded LUT entries.
function setupToneCurve(box, values, commit) {
  const xs = [0, 64, 128, 192, 255];
  const pad = 12, height = 144;
  const sy = y => pad + height * (1 - y / 255);
  const svgNode = (name, attributes) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", name);
    for (const [k, v] of Object.entries(attributes)) el.setAttribute(k, v);
    return el;
  };
  const svg = svgNode("svg", {id:"toneEditor", viewBox:"0 0 279 168", role:"img",
    "aria-label":"色调曲线：拖动控制点，或使用下方对应滑块的方向键。"});
  svg.style.cssText = "display:block;width:100%;max-width:330px;background:#172132;border-radius:6px;touch-action:pan-x pan-y";
  const line = svgNode("polyline", {fill:"none", stroke:"#69efd7", "stroke-width":2});
  const guide = svgNode("line", {x1:pad, x2:pad+255, y1:sy(0), y2:sy(255), stroke:"#728092"});
  svg.append(guide, line);
  const info = document.createElement("small");
  const idle = "上下拖动控制点，松开更新图片；Esc 取消。也可用下方滑块的方向键逐级调整。";
  info.textContent = idle;
  let drag = null;
  const knots = xs.map((x, i) => {
    const point = svgNode("g", {"data-knot":x});
    point.style.cssText = "touch-action:none;cursor:ns-resize";
    point.append(svgNode("circle", {r:10, fill:"transparent"}),
      svgNode("circle", {r:4.5, fill:"#fff", stroke:"#12786a", "stroke-width":2}));
    svg.append(point);
    point.onpointerdown = e => {
      if (drag || e.button !== 0 || !e.isPrimary) return;
      e.preventDefault();
      drag = {i, id:e.pointerId, startY:e.clientY, original:values['y'+x]};
      svg.setPointerCapture(e.pointerId);
      paint();
    };
    return point;
  });
  function paint() {
    const ys = xs.map(x => values['y'+x]);
    if (drag && drag.value !== undefined) ys[drag.i] = drag.value;
    let segment = 0;
    const points = [];
    for (let x = 0; x <= 255; x++) {
      if (x > xs[segment+1]) segment++;
      const t = x - xs[segment], w = xs[segment+1] - xs[segment];
      const y = Math.round(((w-t)*ys[segment] + t*ys[segment+1])/w);
      points.push((x+pad) + "," + sy(y));
    }
    line.setAttribute("points", points.join(" "));
    knots.forEach((k,i) => k.setAttribute("transform", "translate("+(xs[i]+pad)+" "+sy(ys[i])+")"));
    info.textContent = drag ? "输入 " + xs[drag.i] + " → 输出 " + ys[drag.i] + "（松开应用）" : idle;
  }
  function move(e) {
    if (!drag || drag.id !== e.pointerId) return;
    const scale = svg.getScreenCTM()?.d;
    if (!scale) return;
    // Relative to the grab point, so merely pressing the rim never shifts a knot.
    drag.value = Math.max(0, Math.min(255, Math.round(drag.original +
      (drag.startY - e.clientY) * 255 / (height * scale))));
    paint();
  }
  function reset() {
    if (drag) {
      const id = drag.id;
      drag = null;
      if (svg.hasPointerCapture(id)) svg.releasePointerCapture(id);
    }
    paint();
  }
  svg.onpointermove = move;
  svg.onpointerup = e => {
    if (!drag || e.pointerId !== drag.id) return;
    move(e);
    const key = "y"+xs[drag.i], value = drag.value;
    reset();
    if (svg.isConnected && value !== undefined && values[key] !== value) commit(key, value);
  };
  svg.onlostpointercapture = svg.onpointercancel = e => {
    if (drag && e.pointerId === drag.id) reset();
  };
  function escape(e) {
    if (drag && e.key === "Escape") { e.preventDefault(); reset(); }
  }
  const abort = new AbortController();
  window.addEventListener("keydown", escape, {signal:abort.signal});
  window.addEventListener("blur", reset, {signal:abort.signal});
  document.addEventListener("focusin", () => { if (drag) reset(); }, {signal:abort.signal});
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && drag) reset();
  }, {signal:abort.signal});
  box.prepend(svg, info);
  paint();
  return {sync: reset, close() { abort.abort(); reset(); }};
}
