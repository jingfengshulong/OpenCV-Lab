"use strict";

// 在当前步骤的表单内重建，预设网格来自后端的实际结构元素。
function setupMorphology(box, elements) {
  const shape = $("field-shape"),
    size = $("field-k"),
    slider = size.parentElement.nextElementSibling;
  const custom = new Option("自定义 · 尺寸已锁定", "");
  custom.disabled = true;
  shape.add(custom);

  const panel = node("section", ""),
    toolbar = node("div", ""),
    count = node("strong", ""),
    expand = node("button", "放大编辑"),
    editor = node("div", ""),
    grid = node("div", ""),
    rotate = node("button", "顺时针转 90°"),
    center = node("button", "仅中心"),
    hint = node("small", ""),
    dialog = node("dialog", ""),
    close = node("button", "完成");
  panel.className = "elementPanel";
  toolbar.className = "bar";
  grid.className = "elementGrid";
  grid.setAttribute("role", "group");
  grid.setAttribute("aria-label", "形态学结构元素");
  dialog.setAttribute("aria-label", "放大编辑结构元素");
  count.setAttribute("aria-live", "polite");
  toolbar.append(count, expand);
  const actions = node("div", "");
  actions.className = "bar";
  actions.append(rotate, center);
  editor.append(grid, actions, hint);
  panel.append(toolbar, editor, dialog);
  box.append(panel);
  expand.onclick = () => {
    dialog.append(count, editor, close);
    dialog.showModal();
  };
  close.onclick = () => dialog.close();
  dialog.onclose = () => {
    toolbar.prepend(count);
    panel.append(editor);
  };

  const rows = () =>
    Array.isArray(params.shape) ? params.shape : elements[params.shape][params.k];
  function apply(next) {
    params.shape = next;
    draw();
    schedule();
  }
  function toggle(x, y) {
    const next = rows().slice();
    const row = next[y];
    next[y] = row.slice(0, x) + (row[x] === "1" ? "0" : "1") + row.slice(x + 1);
    apply(next);
  }
  rotate.onclick = () => {
    const src = rows();
    apply(src.map((_, x) => src.map((row) => row[x]).reverse().join("")));
  };
  center.onclick = () => {
    const mid = Math.floor(params.k / 2);
    const point = "0".repeat(mid) + "1" + "0".repeat(mid);
    apply(rows().map((_, y) => (y === mid ? point : "0".repeat(params.k))));
  };

  function draw() {
    const manual = Array.isArray(params.shape);
    size.disabled = slider.disabled = manual;
    shape.value = manual ? "" : params.shape;
    panel.hidden = !size.validity.valid;
    if (panel.hidden) return;
    const k = params.k,
      mid = Math.floor(k / 2),
      mask = rows(),
      active = mask.join("").replaceAll("0", "").length;
    count.textContent = k + " × " + k + " · 选中 " + active + " 格";
    hint.textContent =
      "绿色格参与运算，橙框为锚点。至少保留一格。" +
      (manual ? "切换预设后可改尺寸，撤销可恢复手绘核。" : "");
    if (grid.childElementCount !== k * k) {
      grid.replaceChildren();
      grid.style.setProperty("--side", k);
      for (let y = 0; y < k; y++) {
        for (let x = 0; x < k; x++) {
          const cell = node("button", "");
          const anchor = x === mid && y === mid;
          cell.classList.toggle("anchor", anchor);
          cell.title =
            "第 " + (y + 1) + " 行第 " + (x + 1) + " 列" +
            (anchor ? " · 锚点" : "");
          cell.setAttribute("aria-label", cell.title);
          cell.onclick = () => toggle(x, y);
          grid.append(cell);
        }
      }
    }
    for (const [i, cell] of Array.from(grid.children).entries()) {
      const on = mask[Math.floor(i / k)][i % k] === "1";
      cell.setAttribute("aria-pressed", String(on));
      cell.disabled = on && active === 1;
    }
  }
  shape.addEventListener("change", draw);
  size.addEventListener("input", draw);
  slider.addEventListener("input", draw);
  draw();
}
