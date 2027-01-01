"use strict";
const landmarkEditor = (() => {
  const dialog = $("landmarks"), views = $("landmarkViews"), apply = $("applyLandmarks");
  const buttons = [...$("landmarkPairs").querySelectorAll("button")];
  const colors = ["#ffd54a", "#57e8fe", "#ff9cd5"];
  const pixel = (value, size) =>
    Math.floor((Math.round(value * 10000) * (size - 1) + 500000) / 1000000);
  const percent = (v, size) => Math.round(v * 1000000 / (size - 1)) / 10000;
  let session = null;

  // Compact ordinary recipe fields, still editable and available to parameter sweeps.
  function table(spec) {
    const grid = node("div", "");
    grid.className = "landmarkFields";
    grid.append(node("b", "点对"), node("b", "X %"), node("b", "Y %"));
    for (const p of spec) {
      if (p.options) continue;
      const axis = p.key[0];
      if (axis === "x" || axis === "u")
        grid.append(node("span", p.key[1] + (axis === "x" ? " 输入" : " 参考")));
      const field = document.createElement("input");
      Object.assign(field, {type:"number", id:"field-" + p.key, required:true,
        min:p.min, max:p.max, step:p.step, value:params[p.key], title:p.hint});
      field.setAttribute("aria-label", p.label);
      field.oninput = () => {
        if (field.validity.valid) params[p.key] = field.valueAsNumber;
        schedule(selected + "-" + p.key);
      };
      grid.append(field);
    }
    return grid;
  }

  function active(s) {
    return s && s === session && s.rev === revision && dialog.open;
  }
  function area([[x,y],[u,v],[i,j]]) {
    return (u-x)*(j-y) - (i-x)*(v-y);
  }
  function check(s) {
    let error = "";
    for (const {points, fields, label} of s.sides) {
      if (fields.some(f => !f.validity.valid)) {
        error = label + "坐标须为图内整数。";
        break;
      }
      const longest = Math.max(...points.map(([x,y],i) =>
        Math.hypot(x-points[(i+1)%3][0], y-points[(i+1)%3][1])));
      if (Math.abs(area(points)) <= longest * Math.max(.5, longest * .001)) {
        error = label + "三点重合、共线或过于接近直线，请拉开三点。";
        break;
      }
    }
    apply.disabled = !!error;
    $("landmarkStatus").textContent = error ||
      (area(s.sides[0].points) * area(s.sides[1].points) < 0
        ? "两图点序方向相反，结果将包含镜像翻转。请核对编号。"
        : "输入 → 参考。应用后按参考图尺寸输出，超出输入的区域填黑。");
  }
  function draw(s, side) {
    const {canvas, image, points, size:[w,h]} = side;
    const stage = canvas.parentElement;
    const scale = Math.min(stage.clientWidth/w, stage.clientHeight/h);
    if (!scale) return;
    const ratio = Math.min(2, devicePixelRatio);
    canvas.width = Math.max(1, Math.round(w*scale*ratio));
    canvas.height = Math.max(1, Math.round(h*scale*ratio));
    canvas.style.width = w*scale + "px";
    canvas.style.height = h*scale + "px";
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    ctx.scale(ratio, ratio);
    ctx.font = "bold 13px system-ui";
    ctx.textAlign = "center";
    for (const i of [0,1,2].filter(i => i !== s.index).concat(s.index)) {
      const x = (points[i][0]+.5)*scale, y = (points[i][1]+.5)*scale;
      const radius = i === s.index ? 10 : 7;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, 2*Math.PI);
      ctx.moveTo(x-4, y); ctx.lineTo(x+4, y);
      ctx.moveTo(x, y-4); ctx.lineTo(x, y+4);
      ctx.lineWidth = 4; ctx.strokeStyle = "#142832"; ctx.stroke();
      ctx.lineWidth = 2; ctx.strokeStyle = colors[i]; ctx.stroke();
      const dx = x + (x+30 < w*scale ? 17 : -17);
      const dy = y + (y > 27 ? -17 : 17);
      ctx.fillStyle = colors[i]; ctx.beginPath(); ctx.arc(dx,dy,10,0,2*Math.PI); ctx.fill();
      ctx.fillStyle = "#102932"; ctx.fillText(i+1,dx,dy+4);
    }
  }
  function sync(s, side) {
    side.fields.forEach((field,k) => field.value = side.points[s.index][k]);
    draw(s, side);
  }
  function choose(s, i) {
    s.index = i;
    buttons.forEach((b,n) => b.setAttribute("aria-pressed", n === i));
    for (const side of s.sides) sync(s, side);
    check(s);
  }
  buttons.forEach((button,i) => button.onclick = () => choose(session,i));

  function build(s, image, label, axes) {
    const size = [image.naturalWidth, image.naturalHeight];
    const panel = node("section",""), stage = node("div","");
    stage.className = "landmarkStage";
    const canvas = document.createElement("canvas");
    canvas.id = axes === "xy" ? "landmarkInput" : "landmarkReference";
    canvas.setAttribute("aria-label", label + "选点");
    stage.append(canvas);
    const row = node("div","");
    row.className = "bar";
    panel.append(node("strong", label + " · " + size.join(" × ")), stage, row);
    views.append(panel);
    const points = [1,2,3].map(i => [...axes].map((key,k) => pixel(params[key+i],size[k])));
    const side = {canvas, image, size, label, axes, points, fields:[]};
    s.sides.push(side);
    for (let k=0; k<2; k++) {
      const field = document.createElement("input"), axis = k ? "Y" : "X";
      Object.assign(field, {type:"number", min:0, max:size[k]-1, step:1, required:true});
      field.setAttribute("aria-label", label + " " + axis);
      field.oninput = () => {
        if (!active(s)) return;
        if (field.validity.valid) points[s.index][k] = field.valueAsNumber;
        draw(s, side);
        check(s);
      };
      side.fields.push(field);
      const wrapper = node("label",axis);
      wrapper.append(field);
      row.append(wrapper);
    }
    function move(e) {
      if (!active(s) || !canvas.hasPointerCapture(e.pointerId)) return;
      const r = canvas.getBoundingClientRect();
      points[s.index] = [(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]
        .map((t,k) => Math.max(0, Math.min(size[k]-1, Math.floor(t*size[k]))));
      sync(s, side);
      check(s);
    }
    canvas.onpointerdown = e => {
      if (e.button !== 0 || !e.isPrimary) return;
      canvas.setPointerCapture(e.pointerId);
      move(e);
    };
    canvas.onpointermove = move;
    s.observer.observe(stage);
  }
  function clear() {
    session?.controller.abort();
    session?.observer.disconnect();
    session = null;
    views.replaceChildren();
  }
  $("editLandmarks").onclick = async () => {
    if (current?.id !== "landmark_affine" || dialog.open) return;
    if (!templateAsset) return notice("请先上传参考图，再选择对应点。");
    clear();
    const s = session = {rev:revision, sides:[], controller:new AbortController()};
    s.observer = new ResizeObserver(() => {
      if (active(s)) for (const side of s.sides) draw(s, side);
    });
    $("landmarkControls").hidden = apply.disabled = true;
    $("landmarkStatus").textContent = "正在读取本步输入与参考图…";
    dialog.showModal();
    try {
      const input = await stepInput(null,s.controller.signal);
      if (!active(s)) return;
      const images = await Promise.all([input,templateAsset.image].map(async frame => {
        const img = new Image();
        img.src = frame.url;
        await img.decode();
        if (Math.min(img.naturalWidth,img.naturalHeight)<2)
          throw Error("两图的宽高都须至少为 2 像素。");
        return img;
      }));
      if (!active(s)) return;
      build(s,images[0],"第 " + (selected+1) + " 步输入","xy");
      build(s,images[1],"参考图","uv");
      $("landmarkControls").hidden = false;
      choose(s,0);
    } catch (e) {
      if (active(s)) $("landmarkStatus").textContent = "无法选点 · " + e.message;
    }
  };
  apply.onclick = () => {
    const s = session;
    if (!active(s) || apply.disabled) return;
    for (const {axes,points,size} of s.sides) {
      points.forEach((point,i) => point.forEach((v,k) => {
        const key = axes[k] + (i+1);
        if (pixel(params[key],size[k]) !== v) params[key] = percent(v,size[k]);
      }));
    }
    dialog.close();
    select(selected);
  };
  $("cancelLandmarks").onclick = () => dialog.close();
  dialog.onclose = () => { if (!dialog.open) clear(); };
  return {table};
})();
