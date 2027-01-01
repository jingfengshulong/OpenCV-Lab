"""运行 python app.py 后在另一终端运行 python tools/gallery_check.py。"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from playwright.sync_api import expect, sync_playwright

URL = "http://127.0.0.1:8765/"


def verify(b, folder):
    context = b.new_context(viewport={"width": 1440, "height": 930})
    urls, errors = [], []
    context.on("request", lambda req: urls.append(req.url))
    context.on("weberror", lambda exc: errors.append(str(exc.error)))
    t = context.new_page()
    t.set_default_timeout(20000)
    t.add_init_script("""
    window.stat={active:0,peak:0,cards:[]};
    const originalFetch=window.fetch;
    window.fetch=async(url,opts)=>{
      if (url!=='/api/gallery') return originalFetch(url,opts);
      stat.peak=Math.max(stat.peak,++stat.active);
      stat.cards.push(JSON.parse(opts.body));
      try {
        const response=await originalFetch(url,opts);
        if(window.hold) await new Promise(resolve=>{window.release=resolve;document.body.dataset.held="1"});
        return response;
      } finally { --stat.active; }
    }""")
    t.goto(URL)

    def ready():
        expect(t.locator("#download")).to_be_enabled(timeout=20000)
        expect(t.locator("#notice")).to_be_hidden()

    def outputs(n):
        expect(t.locator(".galleryOutput")).to_have_count(n, timeout=20000)
        t.evaluate(
            "Promise.all([...document.querySelectorAll('.galleryOutput')].map(i=>i.decode()))"
        )

    def get(button, name):
        with t.expect_download() as d:
            t.click(button)
        d.value.save_as(folder / name)

    ready()
    a = np.full((800, 1200, 3), 24, np.uint8)
    cv2.rectangle(a, (200, 310), (800, 695), (0, 255, 225), -1)
    cv2.circle(a, (500, 500), 100, (200, 25, 0), -1)
    src = cv2.imencode(".png", a)[1].tobytes()
    (folder / "上传.png").write_bytes(src)
    t.set_input_files("#file", folder / "上传.png")
    expect(t.locator("#name")).to_have_text("上传.png")
    ready()
    assert t.evaluate("stat.cards.length") == 0
    t.click("#galleryOpen")
    outputs(6)
    assert t.evaluate("stat.cards.length") == 6
    operator_count = t.locator("#library>div button:first-child").count()
    expect(t.locator("#galleryCount")).to_contain_text(f"{operator_count} 个算子")
    t.click("#galleryNext")
    outputs(6)
    expect(t.locator("#galleryPage")).to_have_text(f"2 / {(operator_count + 5) // 6}")
    t.click('[data-group="形态学"]')
    outputs(6)
    t.click("#galleryNext")
    outputs(1)
    expect(t.locator(".galleryCaption")).to_contain_text("黑帽")
    t.click('[data-group=""]')
    t.select_option("#gallerySource", "card")
    t.select_option("#galleryCategory", "几何变换")
    t.fill("#galleryQuery", "getRectSubPix")
    outputs(2)
    expect(t.locator(".galleryCaption").first).to_contain_text("裁")
    t.fill("#galleryQuery", "subpixel")
    outputs(1)
    expect(t.locator(".galleryDims")).to_contain_text("384×")
    t.click("#galleryBefore")
    expect(t.locator(".galleryInput")).to_be_visible()
    expect(t.locator(".galleryOutput")).to_be_hidden()
    t.click("#galleryBefore")
    t.evaluate("window.hold=true")
    t.fill("#galleryQuery", "")
    expect(t.locator("body")).to_have_attribute("data-held", "1")
    t.fill("#galleryQuery", "wave_remap")
    t.select_option("#gallerySource", "current")
    t.wait_for_timeout(300)
    t.evaluate("window.hold=false;window.release()")
    outputs(1)
    expect(t.locator(".galleryDims")).to_contain_text("当前原图 · 384×256")
    t.click(".galleryInfo summary")
    expect(t.locator(".galleryInfo details")).to_contain_text("cv2.remap(")
    expect(t.locator(".galleryInfo details")).to_contain_text("振幅 px")
    t.get_by_role("button", name="＋ 追加到末尾").click()
    expect(t.locator("#title")).to_have_text("正弦坐标重映射")
    expect(t.locator("#total")).to_have_text("2 / 16")
    t.fill("#field-amplitude", "29")
    ready()
    expect(t.locator("#script")).to_contain_text("amplitude=29")
    get("#download", "实际.png")
    t.click("#python")
    get("#savePy", "导出.py")
    t.click("#close")
    subprocess.run(
        [sys.executable, "导出.py", "上传.png", "独立.png"], check=True, cwd=folder
    )
    assert (folder / "独立.png").read_bytes() == (folder / "实际.png").read_bytes()
    t.click("#galleryOpen")
    t.select_option("#gallerySource", "current")
    t.fill("#galleryQuery", "phaseCorrelate")
    expect(t.locator(".galleryError")).to_contain_text("需要第二张图")
    with context.expect_page() as opened:
        t.click(".galleryCard a[href*='demo=']")
    page = opened.value
    expect(page.locator("#title")).to_have_text("相位相关平移", timeout=20000)
    expect(page.locator("#templateName")).to_contain_text("右移 24")
    expect(page.locator("#metricGrid")).to_contain_text("23.993", timeout=20000)
    page.close()
    t.select_option("#gallerySource", "recommended")
    t.fill("#galleryQuery", "compareHist")
    expect(t.locator('[data-card="pair_hist"] .galleryOutput')).to_be_visible()
    with context.expect_page() as opened:
        t.click(".galleryCard a[href*='demo=']")
    page = opened.value
    expect(page.locator("#title")).to_have_text("双图直方图比较", timeout=20000)
    expect(page.locator("#metricGrid")).to_contain_text("交集", timeout=20000)
    expect(page.locator("#templateName")).to_contain_text("航图原版")
    page.close()
    t.fill("#galleryQuery", "phase_only")
    outputs(1)
    for width, height in [(1024, 768), (390, 844)]:
        t.set_viewport_size({"width": width, "height": height})
        t.wait_for_timeout(180)
        assert t.evaluate("""()=>['gallery','galleryScroll'].every(id=>{
        let e=document.getElementById(id);return e.scrollWidth<=e.clientWidth+1 && e.clientHeight>120})""")
    t.click("#galleryExit")
    expect(t.locator("#field-amplitude")).to_have_value("29")
    expect(t.locator("#name")).to_have_text("上传.png")
    expect(t.locator("#total")).to_have_text("2 / 16")
    state = t.evaluate("stat")
    assert state["peak"] == 1 and state["active"] == 0
    assert all(url.startswith((URL, "blob:", "data:")) for url in urls), urls
    assert not errors, errors
    print(
        "图鉴请求",
        len(state["cards"]),
        "并发峰值",
        state["peak"],
        "无外站请求和 JS 异常",
    )
    print(
        "分类、变体、翻页、原图、迟到响应、追加、调参、独立脚本 PNG 一致、缺参考图、另开配准样例、双视口通过"
    )
    context.close()


if __name__ == "__main__":
    with sync_playwright() as pw, tempfile.TemporaryDirectory() as directory:
        browser = pw.chromium.launch(executable_path=shutil.which("chromium"))
        verify(browser, Path(directory))
        browser.close()
