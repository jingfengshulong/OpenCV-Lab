"use strict";
(() => {
  const board = $("multiBoard"), grid = $("multiCards"), status = $("multiStatus");
  let files = [], controller;
  function stop() {
    controller?.abort();
    controller = null;
    grid.replaceChildren();
  }
  function figure(title, src) {
    const fig = node("figure", ""), img = node("img", "");
    img.alt = title;
    img.src = src;
    fig.append(node("figcaption", title), img);
    return fig;
  }
  async function compare() {
    stop();
    $("multiClear").disabled = !files.length;
    if (!files.length) {
      status.textContent = "请选择 1–3 张图片，与工作区原图一起验证。";
      return;
    }
    if ($("params").querySelector(":invalid")) {
      status.textContent = "请先回到工作区修正无效参数。";
      return;
    }
    const config = { recipe: recipe(), template: templateAsset?.token },
      line = new Blob([JSON.stringify(config), "\n"]),
      main = JSON.stringify({ ...config, token, thumbnail: true });
    if (line.size > 65537 || new Blob([main]).size > 65536) {
      status.textContent = "配方过大，请先减少步骤或笔画。";
      return;
    }
    controller = new AbortController();
    const { signal } = controller, rev = revision;
    const valid = () => !signal.aborted && board.open && rev === revision;
    const inputs = [null, ...files], names = [
      "工作区 · " + $("name").textContent, ...files.map((f) => f.name),
    ];
    let done = 0, failed = 0;
    const cards = names.map((name) => {
      const card = node("section", "");
      card.append(node("h3", name), node("small", "等待验证"));
      grid.append(card);
      return card;
    });
    for (const [i, file] of inputs.entries()) {
      if (!valid()) return;
      const card = cards[i], note = card.lastChild;
      status.textContent = "正在验证 " + (i + 1) + "/" + inputs.length;
      note.textContent = "计算中…";
      try {
        if (file && file.size > 12 * 1024 * 1024) throw Error("图片不能大于 12 MiB");
        const data = file
          ? await request("compare-image", new Blob([line, file]), signal)
          : await request("render", main, signal);
        if (!valid()) return;
        card.append(figure("输入", (file ? data.input : original).url),
          figure("最终结果", data.image.url));
        const input = file ? data.inputFrame : original;
        note.textContent = input.width + " × " + input.height + " → " +
          data.frame.width + " × " + data.frame.height + " px";
        done++;
      } catch (e) {
        if (!valid()) return;
        note.textContent = "未完成：" + e.message;
        failed++;
      }
    }
    if (valid()) status.textContent = "验证完成：" + done + " 张成功，" + failed + " 张失败。";
  }
  $("multiOpen").onclick = () => { board.showModal(); compare(); };
  $("multiClose").onclick = () => board.close();
  board.addEventListener("close", () => { if (!board.open) stop(); });
  $("multiPick").onclick = () => $("multiFiles").click();
  $("multiFiles").onchange = (e) => {
    const picked = [...e.target.files];
    e.target.value = "";
    if (!picked.length) return;
    if (picked.length > 3) {
      files = [];
      compare();
      status.textContent = "一次最多选择 3 张对照图片，请重新选择。";
      return;
    }
    files = picked;
    compare();
  };
  $("multiClear").onclick = () => { files = []; compare(); };
})();
