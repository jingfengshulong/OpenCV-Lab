"use strict";
const lineInspector = (() => {
  const details = $("profileDetails"), axis = $("profileAxis"), pos = $("profilePos"),
    graph = $("profilePlot"), marker = $("profileMarker");
  let last = null, snapshot = null, lastAxis = "";
  function valid() {
    return inspectDialog.open && inspectSnapshot && inspectSnapshot.rev === revision &&
      !$("download").disabled && details.open;
  }
  function scan(img, row, fixed, channel) {
    const w = row ? img.naturalWidth : 1, h = row ? 1 : img.naturalHeight;
    const canvas = document.createElement("canvas");
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext("2d", {willReadFrequently: true});
    ctx.drawImage(img, row ? 0 : fixed, row ? fixed : 0, w, h, 0, 0, w, h);
    return {fixed, samples: labLineProfile.values(ctx.getImageData(0, 0, w, h).data, channel)};
  }
  function plot(series, from, to) {
    const ctx = graph.getContext("2d"), w = graph.width, h = graph.height;
    const left = 30, right = w - 8, top = 5, bottom = h - 17;
    ctx.clearRect(0, 0, w, h); ctx.font = "12px sans-serif"; ctx.lineWidth = 1;
    ctx.fillStyle = "#304650"; ctx.strokeStyle = "#c7d3d5"; ctx.setLineDash([]);
    for (const tick of [0, 128, 255]) {
      const y = bottom - (bottom-top)*tick/255;
      ctx.fillText(String(tick), 2, Math.max(11, y+3));
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    }
    ctx.fillText(from, left, h-2); ctx.fillText(to, right-ctx.measureText(to).width, h-2);
    for (const [a, color, dash] of series) {
      ctx.strokeStyle = ctx.fillStyle = color; ctx.lineWidth = 1.5; ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i < a.length; i++) {
        const x = left + (right-left)*i/Math.max(1,a.length-1), y = bottom - (bottom-top)*a[i]/255;
        if (a.length === 1) ctx.fillRect(x-2,y-2,4,4);
        else if (i === 0) ctx.moveTo(x,y); else ctx.lineTo(x,y);
      }
      ctx.stroke();
    }
  }
  const fields = [...$("segmentControls").querySelectorAll("input")];
  const grid = $("profileGrid"), [line, start, end] = $("segmentOverlay").querySelectorAll("line, circle");
  const info = $("profileInfo"), saveButton = $("saveProfile");
  function clearPoints() {
    for (const field of fields) field.value = "";
    last = null;
  }
  const twoPoints = () => axis.value === "segment" || axis.value === "region";
  function mode(layer) {
    if (inspectDialog.dataset.profileGrid === layer && lastAxis === axis.value) return;
    const active = !!layer;
    inspectDialog.dataset.profileGrid = layer;
    const region = active && axis.value === "region";
    regionInspector.hide();
    graph.hidden = region;
    $("regionHint").hidden = !region;
    saveButton.textContent = region ? "下载选区 JSON" : "下载剖面 CSV";
    $("saveInspect").textContent = region ? "下载整图 JSON" : "下载统计 JSON";
    $("gridChoice").hidden = $("segmentControls").hidden = !active;
    $("segmentHint").hidden = !active || region;
    $("segmentNote").hidden = !active;
    $("compareNote").hidden = $("scanHint").hidden = pos.parentElement.hidden = active;
    graph.setAttribute("aria-label", active
      ? "所选通道沿起点到终点的强度曲线，数据可下载为 CSV"
      : "基准实线、结果虚线的强度曲线，数据可下载为 CSV");
    sizeWipe();
    if (inspectSnapshot) samplePair(Number($("split").value) / 100, 0.5);
  }
  function point(ev) {
    if (!valid() || !twoPoints() || !ev.isPrimary || ev.button !== 0) return;
    const rect = wipe.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const {width, height} = snapshot[grid.value].report;
    const x = Math.min(width-1, Math.floor(unit((ev.clientX-rect.left)/rect.width)*width));
    const y = Math.min(height-1, Math.floor(unit((ev.clientY-rect.top)/rect.height)*height));
    samplePair((x+.5)/width, (y+.5)/height);
    const next = fields.slice(0,2).every(f => f.validity.valid) &&
      fields.slice(2).some(f => !f.validity.valid) ? 2 : 0;
    if (!next) clearPoints();
    fields[next].value = x;
    fields[next+1].value = y;
    last = null;
    refresh();
  }
  function sampleSegment(img, a, b, image, step) {
    const path = labLineProfile.segment(img.naturalWidth, img.naturalHeight, a, b);
    // A one-pixel strip avoids retaining a second full RGBA copy of the image.
    const strip = document.createElement("canvas");
    strip.width = path.points.length; strip.height = 1;
    const ctx = strip.getContext("2d", {willReadFrequently: true});
    ctx.imageSmoothingEnabled = false;
    path.points.forEach(({x,y}, i) => ctx.drawImage(img, x,y,1,1, i,0,1,1));
    const bytes = ctx.getImageData(0,0,strip.width,1).data;
    const channels = Object.fromEntries(["gray","b","g","r"].map(c =>
      [c, labLineProfile.values(bytes,c)]));
    return {...path, channels, image, step};
  }
  function showSelection(channel) {
    const region = axis.value === "region";
    const {report: {width, height}, image} = snapshot[grid.value];
    grid.options[0].textContent = $("resultTitle").textContent;
    grid.options[1].textContent = snapshot.label;
    const label = grid.selectedOptions[0].textContent;
    $("segmentNote").textContent = snapshot.message + label + " · " + width + " × " + height +
      (region ? " px。点两个对角像素或输入坐标，含四边。再点一次重选。"
        : " px。依次点起点和终点，也可输入坐标。再点一次开始新线段。");
    fields.forEach((f,i) => {
      f.min = 0; f.max = (i%2 ? height : width)-1; f.required = true;
    });
    function mark(circle, offset) {
      const pair = fields.slice(offset, offset+2);
      const ok = pair.every(f => f.validity.valid);
      circle.style.display = ok ? "" : "none";
      if (!ok) return null;
      const [x,y] = pair.map(f => f.valueAsNumber);
      circle.setAttribute("cx", (x+.5)/width*100 + "%");
      circle.setAttribute("cy", (y+.5)/height*100 + "%");
      return [x,y];
    }
    const a = mark(start,0), b = mark(end,2);
    saveButton.disabled = !a || !b;
    line.style.display = !region && a && b ? "" : "none";
    if (!a || !b) {
      regionInspector.hide();
      last = null;
      graph.getContext("2d").clearRect(0,0,graph.width,graph.height);
      const invalid = fields.some(f => f.validity.badInput || (!f.validity.valid && !f.validity.valueMissing));
      info.textContent = invalid ? "请用图内整数坐标，x 为 0–" + (width-1) + "，y 为 0–" + (height-1)
        : a ? "起点 (" + a.join(", ") + ") · 请指定终点" : "请指定起点";
      return;
    }
    const source = grid.value === "before" ? snapshot.baseline : "result";
    const step = source === "original" || !snapshot.plan ? "" : snapshot.plan.target+1;
    if (region) {
      try {
        last ??= regionInspector.read(image, a, b, source, step);
        regionInspector.show(last, channel);
        const r = last.rect;
        info.textContent = label + " · 选区 " + r.width + " × " + r.height +
          " · " + last.pixel_count + " 像素";
      } catch {
        last = null;
        regionInspector.hide();
        saveButton.disabled = true;
        info.textContent = "无法读取选区像素，请重新选择或缩小范围。";
      }
      return;
    }
    for (const c of ["x","y"]) {
      line.setAttribute(c+"1", start.getAttribute("c"+c));
      line.setAttribute(c+"2", end.getAttribute("c"+c));
    }
    last ??= sampleSegment(image, a, b, source, step);
    const samples = last.channels[channel];
    const distance = Number(last.length.toFixed(3)) + " px";
    const plane = $("plane").selectedOptions[0].textContent;
    info.textContent = label + " · 长度 " + distance + " · " + samples.length + " 点 · " + plane +
      "范围 " + Math.min(...samples) + "–" + Math.max(...samples);
    plot([[samples, grid.value === "before" ? "#146c64" : "#b14d1f", []]], "0", last.length ? distance : "");
  }
  function refresh() {
    const measuring = valid() && twoPoints();
    marker.hidden = true;
    mode(measuring ? grid.value : "");
    if (!valid()) {
      clearPoints();
      saveButton.disabled = true;
      snapshot = null;
      return;
    }
    const channel = ({0:"r",1:"g",2:"b"})[$("plane").value] || "gray";
    if (measuring) {
      if (snapshot !== inspectSnapshot || lastAxis !== axis.value) clearPoints();
      snapshot = inspectSnapshot;
      lastAxis = axis.value;
      showSelection(channel);
      return;
    }
    saveButton.disabled = false;
    const row = axis.value === "row", a = inspectSnapshot.before.image, b = inspectSnapshot.after.image;
    const n = row ? a.naturalHeight : a.naturalWidth, m = row ? b.naturalHeight : b.naturalWidth;
    pos.max = n - 1;
    if (snapshot !== inspectSnapshot || lastAxis !== axis.value) pos.value = Math.floor((n - 1)/2);
    snapshot = inspectSnapshot; lastAxis = axis.value;
    const i = Number(pos.value), j = labLineProfile.coordinate(i, n, m);
    const {baseline, label} = inspectSnapshot;
    const input = scan(a,row,i,channel), result = scan(b,row,j,channel);
    last = {axis:axis.value, channel, baseline, [baseline]:input, result};
    const name = row ? "行 y" : "列 x", along = row ? "x" : "y";
    $("profileInfo").textContent = label + ' ' + name + '=' + i + '（' + along + '=0–' +
      (input.samples.length-1) + '），' + $("resultTitle").textContent + ' ' + name + '=' + j +
      '（' + along + '=0–' + (result.samples.length-1) + '）。';
    marker.hidden = false;
    marker.className = row ? "profileRow" : "profileCol";
    marker.style.setProperty("--line-pos", ((i + .5)/n*100) + "%");
    plot([[input.samples, "#146c64", []], [result.samples, "#b14d1f", [5,3]]], "0%", "100%");
  }
  details.addEventListener("toggle", refresh);
  axis.onchange = refresh; pos.oninput = refresh;
  grid.onchange = $("clearSegment").onclick = () => {
    clearPoints();
    refresh();
  };
  for (const f of fields) f.oninput = () => {
    last = null;
    refresh();
  };
  saveButton.onclick = () => {
    if (!last || !valid() || snapshot !== inspectSnapshot) return;
    if (axis.value === "region")
      save("opencv-lab-roi.json", JSON.stringify(last, null, 2), "application/json");
    else if (axis.value === "segment") save("opencv-lab-segment.csv", labLineProfile.segmentCsv(last));
    else save("opencv-lab-line-profile.csv", labLineProfile.csv(last));
  };
  return {refresh, point, close() {
    details.open = false;
    if (twoPoints()) axis.value = "row";
    grid.value = "after";
    refresh();
  }};
})();
