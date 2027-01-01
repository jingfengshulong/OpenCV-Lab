"use strict";
// 直接从完整 PNG 取样，显示缩放不改变像素值。
const sampler = document.createElement("canvas");
sampler.width = sampler.height = 1;
const pixelContext = sampler.getContext("2d", { willReadFrequently: true });
const unit = (v) => Math.max(0, Math.min(1, v));
const luminance = labImageStats.luminance;
function samplePixel(img, u, v) {
  if (!img.complete || !img.naturalWidth) return null;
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
  return {x, y, r, g, b, alpha};
}
function probe(img, u, v) {
  const pixel = samplePixel(img, u, v);
  if (!pixel) return "";
  const {x, y, r, g, b, alpha} = pixel;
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
// A persistent label belongs to the particular frame and layout that was
// sampled. Keyboard edits and resize/scroll can change them without a pointer
// move, so never leave an old value alongside a newly displayed image.
const pixelHint = "处理图 uint8 · 悬停查看像素";
let activePixel = null;
function invalidatePixel() {
  activePixel = null;
  if ($("pixel").textContent !== pixelHint) $("pixel").textContent = pixelHint;
}
const pixelRect = (img) => {
  const {left, top, width, height} = img.getBoundingClientRect();
  return [left, top, width, height];
};
function checkPixelGeometry() {
  if (activePixel && pixelRect(activePixel.img).some((v, i) => v !== activePixel.rect[i]))
    invalidatePixel();
}
window.labPixelProbe = { invalidate: invalidatePixel, checkGeometry: checkPixelGeometry };
window.addEventListener("scroll", checkPixelGeometry, true);
for (const img of [$("before"), $("after")]) {
  img.onpointermove = (ev) => {
    if (img.id === "after" && $("download").disabled) {
      invalidatePixel();
      return;
    }
    const rect = pixelRect(img), [left, top, width, height] = rect;
    const value = width > 0 && height > 0
      ? probe(img, (ev.clientX - left) / width, (ev.clientY - top) / height)
      : "";
    if (!value) { invalidatePixel(); return; }
    activePixel = {img, rect};
    $("pixel").textContent = (img.id === "before" ? "原图" : "结果") +
      " · uint8 处理值 " + value;
  };
  img.onpointerleave = () => {
    if (activePixel?.img === img) invalidatePixel();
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
  canvas.width = canvas.height = 1;
  return {image: img, ...labImageStats.measure(bytes, w, h)};
}
// Keep decoded frames and measurements only for this open dialog.
let inspection = null, inspectSnapshot = null;
function drawStats() {
  if (!inspectSnapshot || !inspectDialog.open || inspectSnapshot.rev !== revision) return;
  const plane = ({0: "r", 1: "g", 2: "b"})[$("plane").value] || "gray";
  const box = $("charts");
  box.replaceChildren();
  for (const id of ["before", "after"]) {
    const card = node("section", "");
    const label = id === "before" ? inspectSnapshot.label : $("resultTitle").textContent;
    const {image: img, bins: channels, report} = inspectSnapshot[id];
    card.append(
      node(
        "strong",
        label + " · " + img.naturalWidth + "×" + img.naturalHeight,
      ),
    );
    const bins = channels[plane], {mean, std, minimum, maximum, p05, p95, p95_minus_p05,
      fraction_at_0, fraction_at_255} = report.planes[plane];
    const chart = document.createElement("canvas");
    chart.width = 512;
    chart.height = 176;
    const ctx = chart.getContext("2d"),
      peak = Math.log1p(Math.max(...bins));
    ctx.fillStyle = id === "before" ? "#178177" : "#bf602f";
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
    output.id = "probe-" + id;
    const span = node("div", `P5–P95：${p05}–${p95}（跨度 ${p95_minus_p05}）`);
    const ends = node("div", `值为 0：${(fraction_at_0 * 100).toFixed(2)}% · 值为 255：${(fraction_at_255 * 100).toFixed(2)}%`);
    const focus = node("div", "灰度拉普拉斯方差：" + (report.gray_laplacian_variance === null
      ? "—（宽高须 ≥ 3）" : report.gray_laplacian_variance.toFixed(2)));
    card.append(chart, summary, span, ends, focus, output);
    box.append(card);
  }
  box.append(node("small", "256 级直方图，各图独立对数纵轴。分位数及端点比例跟随所选通道；拉普拉斯方差始终按灰度计算，去掉一圈边界。仅宜对照同一场景、同一尺寸；噪声也会提高方差。"));
  samplePair(Number($("split").value) / 100, 0.5);
  lineInspector.refresh();
}
function samplePair(u, v) {
  for (const id of ["before", "after"]) {
    const output = $("probe-" + id);
    const layer = inspectDialog.dataset.profileGrid;
    if (output && inspectSnapshot) output.textContent =
      layer && layer !== id ? "" : probe(inspectSnapshot[id].image, u, v);
  }
}
function splitAt(p) {
  $("frontLayer").style.clipPath = "inset(0 " + (100 - p) + "% 0 0)";
  $("divider").style.left = p + "%";
}
function sizeWipe() {
  if (!inspectDialog.open || !inspectSnapshot) return;
  const box = wipe.parentElement;
  const {width, height} = inspectSnapshot[inspectDialog.dataset.profileGrid || "before"].report;
  const f = Math.min(box.clientWidth / width, box.clientHeight / height);
  wipe.style.width = width * f + "px";
  wipe.style.height = height * f + "px";
}
new ResizeObserver(sizeWipe).observe(wipe.parentElement);

function loadingBaseline(busy) {
  const grid = inspectDialog.querySelector(".geoGrid");
  grid.style.visibility = busy ? "hidden" : "";
  grid.inert = busy;
  $("saveInspect").disabled = $("saveProfile").disabled = busy;
  $("plane").disabled = busy;
  if (busy) lineInspector.refresh();
}
function showBaseline(session, message = "") {
  const {rev, plan, after} = session;
  const baseline = $("inspectBase").value;
  const useInput = baseline === "step_input";
  const before = useInput ? session.input : session.original;
  const label = useInput ? `第 ${plan.target + 1} 步输入` : "原图";
  inspectSnapshot = {rev, baseline, before, after, label, plan, message};
  const same = before.report.width === after.report.width &&
    before.report.height === after.report.height;
  const origin = useInput && plan.previous >= 0 ? `第 ${plan.previous + 1} 步输出` : "原图";
  $("compareNote").textContent = message +
    (useInput ? label + "来自" + origin + "。" +
      (plan.enabled ? "" : "该步已禁用，输入原样传递。") : "") +
    ($("outMeta").textContent.includes("BGRA") ? "透明区域按黑色计入直方图。" : "") +
    "读数来自 8 位处理 PNG，不是原始文件位深。拖动分界线或下方滑块。" +
    (same ? "同尺寸对照，几何变换后内容可能错位。"
      : "尺寸不同，结果仅在此处拉伸至基准矩形。按相对位置分别显示两图坐标，未做配准。");
  $("baseLabel").textContent = $("frontLayer").alt = label;
  $("frontLayer").src = before.image.src;
  $("frontLayer").classList.toggle("alpha", before === after && $("after").classList.contains("alpha"));
  loadingBaseline(false);
  sizeWipe();
  drawStats();
  splitAt(Number($("split").value));
}

$("inspectBase").onchange = async () => {
  const session = inspection;
  if (!session || !inspectDialog.open || session.rev !== revision) return;
  session.controller?.abort();
  const {plan} = session;
  if ($("inspectBase").value === "original" || session.input) {
    showBaseline(session);
    return;
  }
  // Only the prefix through the previous enabled step is needed.
  const controller = session.controller = new AbortController();
  const active = () => !controller.signal.aborted && inspection === session &&
    session.rev === revision && inspectDialog.open && !$("download").disabled;
  inspectSnapshot = null;
  loadingBaseline(true);
  $("compareNote").textContent = `正在读取第 ${plan.target + 1} 步输入…`;
  try {
    const frame = await stepInput(null, controller.signal, plan.previous + 1);
    if (!active()) return;
    const img = new Image();
    img.src = frame.url;
    await img.decode();
    if (!active()) return;
    session.input = stats(img);
  } catch (error) {
    if (!active()) return;
    $("inspectBase").value = "original";
    showBaseline(session, "步骤输入读取失败，已恢复原图对照（" + error.message + "）。");
    return;
  }
  showBaseline(session);
};

$("compare").onclick = async () => {
  const rev = revision;
  try {
    await Promise.all([$("before").decode(), $("after").decode()]);
  } catch {
    if (rev === revision) notice("无法解码对照图片，请重新载入。");
    return;
  }
  if (inspectDialog.open || rev !== revision || $("download").disabled) return;
  const plan = labImageStats.comparisonStep(steps, intermediate ? selected : -1);
  const original = stats($("before")), after = stats($("after"));
  inspection = {rev, plan, original, after,
    input: !plan || plan.previous < 0 ? original : !plan.enabled ? after : null};
  $("inspectBase").value = "original";
  $("inspectBase").options[1].disabled = !plan;
  $("inspectBase").options[1].textContent = plan ? `第 ${plan.target + 1} 步输入` : "无启用步骤";
  $("backLayer").src = $("after").src;
  inspectDialog.showModal();
  showBaseline(inspection);
};
$("exitInspect").onclick = () => inspectDialog.close();
inspectDialog.onclose = () => {
  if (inspectDialog.open) return; // Ignore a queued close event after reopening.
  inspection?.controller?.abort();
  inspection = inspectSnapshot = null;
  lineInspector.close();
  $("frontLayer").removeAttribute("src");
  $("backLayer").removeAttribute("src");
};
$("saveInspect").onclick = () => {
  const s = inspectSnapshot;
  if (!s || !inspectDialog.open || s.rev !== revision || $("download").disabled) return;
  save("opencv-lab-statistics.json", JSON.stringify({
    schema: s.baseline === "original" ? "opencv-lab/inspection-v1" : "opencv-lab/step-inspection-v1",
    result_view: $("resultTitle").textContent,
    percentile: "nearest rank", endpoints: "fractions at exactly 0 and 255",
    gray: "(9798*R + 19235*G + 3735*B + 16384) >> 15; fully transparent counts as black",
    laplacian: "population variance of 4-neighbour gray Laplacian, interior pixels only",
    ...(s.baseline === "original" ? {original: s.before.report} : {
      target_step: s.plan.target + 1, step_enabled: s.plan.enabled,
      previous_step: s.plan.previous < 0 ? null : s.plan.previous + 1,
      step_input: s.before.report,
    }),
    result: s.after.report,
  }, null, 2));
};
$("plane").onchange = drawStats;
$("split").oninput = () => {
  const p = Number($("split").value);
  splitAt(p);
  samplePair(p / 100, 0.5);
};
wipe.onpointerdown = (ev) => {
  if (inspectDialog.dataset.profileGrid) return lineInspector.point(ev);
  wipe.setPointerCapture(ev.pointerId);
  wipe.onpointermove(ev);
};
wipe.onpointermove = (ev) => {
  const rect = wipe.getBoundingClientRect(),
    x = unit((ev.clientX - rect.left) / rect.width),
    y = unit((ev.clientY - rect.top) / rect.height);
  if (!inspectDialog.dataset.profileGrid && wipe.hasPointerCapture(ev.pointerId)) {
    $("split").value = Math.round(x * 100);
    splitAt(x * 100);
  }
  samplePair(x, y);
};
