"use strict";
// 直接从完整 PNG 取样，显示缩放不改变像素值。
const sampler = document.createElement("canvas");
sampler.width = sampler.height = 1;
const pixelContext = sampler.getContext("2d", { willReadFrequently: true });
const unit = (v) => Math.max(0, Math.min(1, v));
const luminance = (r, g, b) => (r * 9798 + g * 19235 + b * 3735 + 16384) >> 15;
function probe(img, u, v) {
  if (!img.complete || !img.naturalWidth) return "";
  const x = Math.min(
    img.naturalWidth - 1,
    Math.floor(unit(u) * img.naturalWidth),
  );
  const y = Math.min(
    img.naturalHeight - 1,
    Math.floor(unit(v) * img.naturalHeight),
  );
  pixelContext.clearRect(0, 0, 1, 1);
  pixelContext.drawImage(img, x, y, 1, 1, 0, 0, 1, 1);
  const [r, g, b, alpha] = pixelContext.getImageData(0, 0, 1, 1).data;
  if (alpha === 0) return "(" + x + ", " + y + ") 全透明 · α 0";
  return (
    "(" +
    x +
    ", " +
    y +
    ") RGB " +
    [r, g, b].join(", ") +
    " · 灰度 " +
    luminance(r, g, b)
  );
}
for (const img of [$("before"), $("after")]) {
  img.onpointermove = (ev) => {
    if (img.id === "after" && $("download").disabled) return;
    const r = img.getBoundingClientRect();
    $("pixel").textContent =
      (img.id === "before" ? "原图 " : "结果 ") +
      probe(
        img,
        (ev.clientX - r.left) / r.width,
        (ev.clientY - r.top) / r.height,
      );
  };
  img.onpointerleave = () => {
    $("pixel").textContent = "全分辨率计算 · 悬停查看像素";
  };
}
const inspectDialog = $("inspector"),
  wipe = $("wipe");
function stats(img) {
  const canvas = document.createElement("canvas");
  const w = (canvas.width = img.naturalWidth),
    h = (canvas.height = img.naturalHeight);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const bytes = ctx.getImageData(0, 0, w, h).data;
  const bins = new Uint32Array(256),
    plane = $("plane").value;
  const channel = Number(plane);
  let sum = 0,
    squares = 0;
  for (let i = 0; i < bytes.length; i += 4) {
    const v =
      plane === "gray"
        ? luminance(bytes[i], bytes[i + 1], bytes[i + 2])
        : bytes[i + channel];
    bins[v]++;
    sum += v;
    squares += v * v;
  }
  canvas.width = canvas.height = 1;
  const count = w * h,
    mean = sum / count;
  const std = Math.sqrt(Math.max(0, squares / count - mean * mean));
  return {
    bins,
    mean,
    std,
    minimum: bins.findIndex((x) => x),
    maximum: bins.findLastIndex((x) => x),
  };
}
function drawStats() {
  const box = $("charts");
  box.replaceChildren();
  for (const img of [$("before"), $("after")]) {
    const card = node("section", "");
    const label = img.id === "before" ? "原图" : $("resultTitle").textContent;
    card.append(
      node(
        "strong",
        label + " · " + img.naturalWidth + "×" + img.naturalHeight,
      ),
    );
    const { bins, mean, std, minimum, maximum } = stats(img);
    const chart = document.createElement("canvas");
    chart.width = 512;
    chart.height = 176;
    const ctx = chart.getContext("2d"),
      peak = Math.log1p(Math.max(...bins));
    ctx.fillStyle = img.id === "before" ? "#178177" : "#bf602f";
    bins.forEach((n, i) =>
      ctx.fillRect(i * 2, 176, 2, (-Math.log1p(n) * 175) / peak),
    );
    chart.title = "横轴 0–255，纵轴按本图 log(1+频数) 归一化";
    const summary = node(
      "p",
      "范围 " +
        minimum +
        "–" +
        maximum +
        " · 均值 " +
        mean.toFixed(1) +
        " · 标准差 " +
        std.toFixed(1),
    );
    const output = node("output", "");
    output.id = "probe-" + img.id;
    card.append(chart, summary, output);
    box.append(card);
  }
  box.append(node("small", "256 级直方图 · 各图独立对数纵轴"));
  samplePair(Number($("split").value) / 100, 0.5);
}
function samplePair(u, v) {
  for (const id of ["before", "after"]) {
    const output = $("probe-" + id);
    if (output) output.textContent = probe($(id), u, v);
  }
}
function splitAt(p) {
  $("frontLayer").style.clipPath = "inset(0 " + (100 - p) + "% 0 0)";
  $("divider").style.left = p + "%";
}
function sizeWipe() {
  if (!inspectDialog.open) return;
  const box = wipe.parentElement;
  const f = Math.min(
    box.clientWidth / original.width,
    box.clientHeight / original.height,
  );
  wipe.style.width = original.width * f + "px";
  wipe.style.height = original.height * f + "px";
}
new ResizeObserver(sizeWipe).observe(wipe.parentElement);
$("compare").onclick = async () => {
  const rev = revision;
  await Promise.all([$("before").decode(), $("after").decode()]).catch(
    () => {},
  );
  if (rev !== revision || !$("after").naturalWidth || $("download").disabled)
    return;
  const same =
    original.width === $("after").naturalWidth &&
    original.height === $("after").naturalHeight;
  $("compareNote").textContent =
    ($("outMeta").textContent.includes("BGRA")
      ? "透明区域按黑色计入直方图。"
      : "") +
    "拖动分界线或下方滑块。" +
    (same
      ? "同尺寸对照，几何变换后内容可能错位。"
      : "尺寸不同，结果仅在此处拉伸至原图矩形。按相对位置分别显示两图坐标，未做配准。");
  $("frontLayer").src = original.url;
  $("backLayer").src = $("after").src;
  inspectDialog.showModal();
  sizeWipe();
  drawStats();
  splitAt(Number($("split").value));
};
$("exitInspect").onclick = () => inspectDialog.close();
inspectDialog.onclose = () => {
  $("frontLayer").removeAttribute("src");
  $("backLayer").removeAttribute("src");
};
$("plane").onchange = drawStats;
$("split").oninput = () => {
  const p = Number($("split").value);
  splitAt(p);
  samplePair(p / 100, 0.5);
};
wipe.onpointerdown = (ev) => {
  wipe.setPointerCapture(ev.pointerId);
  wipe.onpointermove(ev);
};
wipe.onpointermove = (ev) => {
  const rect = wipe.getBoundingClientRect(),
    x = unit((ev.clientX - rect.left) / rect.width),
    y = unit((ev.clientY - rect.top) / rect.height);
  if (wipe.hasPointerCapture(ev.pointerId)) {
    $("split").value = Math.round(x * 100);
    splitAt(x * 100);
  }
  samplePair(x, y);
};
