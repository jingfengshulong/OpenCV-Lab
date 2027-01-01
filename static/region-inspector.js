"use strict";
// Local measurement only. The selected rectangle never enters the recipe.
const regionInspector = (() => {
  const outline = $("regionOutline"), panel = $("regionStats");
  function hide() {
    panel.hidden = true;
    outline.style.display = "none";
  }

  function read(img, a, b, image, step) {
    const width = img.naturalWidth, height = img.naturalHeight;
    const strip = document.createElement("canvas");
    let ctx;
    try {
      const stats = labImageStats.region(width, height, a, b, (x,y,w,h) => {
        if (!ctx) {
          strip.width = w;
          strip.height = h;
          ctx = strip.getContext("2d", {willReadFrequently:true});
          ctx.imageSmoothingEnabled = false;
        }
        ctx.clearRect(0,0,w,h);
        ctx.drawImage(img,x,y,w,h,0,0,w,h);
        return ctx.getImageData(0,0,w,h).data;
      });
      return {
        schema: "opencv-lab/roi-v1", image, step: step || null,
        image_width: width, image_height: height,
        coordinates: "zero-based pixel indices from top left, x right, y down; rect = x,y,width,height",
        gray: "(9798*R + 19235*G + 3735*B + 16384) >> 15; fully transparent counts as black",
        std: "population", percentile: "nearest rank",
        ...stats,
      };
    } finally {
      strip.width = strip.height = 1;
    }
  }

  function show(data, channel) {
    const {x,y,width,height} = data.rect;
    // The frame follows the outer pixel edges, not the two corner centres.
    outline.setAttribute("x", x/data.image_width*100 + "%");
    outline.setAttribute("y", y/data.image_height*100 + "%");
    outline.setAttribute("width", width/data.image_width*100 + "%");
    outline.setAttribute("height", height/data.image_height*100 + "%");
    outline.style.display = "";
    panel.hidden = false;
    const body = $("regionRows");
    body.replaceChildren();
    const names = {gray:"灰度", b:"蓝 B", g:"绿 G", r:"红 R"};
    for (const [key,name] of Object.entries(names)) {
      const {mean,std,minimum,maximum} = data.planes[key];
      const tr = node("tr", "");
      tr.classList.toggle("selected", key === channel);
      tr.append(node("th",name), node("td",mean.toFixed(2)), node("td",std.toFixed(2)),
        node("td",minimum), node("td",maximum));
      body.append(tr);
    }
    const bins = data.histograms[channel], peak = Math.max(...bins);
    $("regionCaption").textContent = "选区 · " + names[channel] + "直方图 · 峰值 " + peak + " 像素";
    const plot = $("regionHistogram"), ctx = plot.getContext("2d");
    ctx.clearRect(0,0,plot.width,plot.height);
    ctx.fillStyle = {gray:"#426776", b:"#3169b1", g:"#087d70", r:"#b14d1f"}[channel];
    bins.forEach((n,i) => {
      const h = Math.ceil(108 * Math.log1p(n) / Math.log1p(peak));
      if (n) ctx.fillRect(i*2, 108-h, 2, h);
    });
  }
  return {hide, read, show};
})();
