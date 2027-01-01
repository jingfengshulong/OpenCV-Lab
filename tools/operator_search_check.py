"""Exercise the real workbench and gallery with the same multi-field queries."""

import os

from playwright.sync_api import expect, sync_playwright


def verify(page):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(os.environ["LAB_URL"])
    expect(page.locator("#download")).to_be_enabled()
    search = page.locator("#search")
    rows = page.locator("#library > div")
    original_count = rows.count()
    original_code = page.locator("#script").text_content()
    for q, op in [
        ("局部亮度  SIGMA   高斯标准差", "ssim_map"),
        ("滤波 核尺寸 cv2.GaussianBlur", "gaussian"),
        ("高斯模糊 blur GAUSSIAN", "gaussian"),
        ("周期条纹 notch-reject", "notch_reject"),
        ("ky 陷波 NOTCH_REJECT", "notch_reject"),
        ("角点列数 corners find chessboard", "chessboard_corners"),
    ]:
        search.fill(q)
        expect(rows).to_have_count(1)
        expect(rows.locator("button").first).to_have_attribute(
            "data-library-focus", "choose:" + op
        )
        expect(search).to_be_focused()

    q = "高斯模糊　SIGMA"
    search.fill(q)
    star = rows.locator('[data-library-focus="favorite:gaussian"]')
    star.focus()
    page.keyboard.press("Space")
    expect(star).to_be_focused()
    expect(star).to_have_attribute("aria-pressed", "true")
    page.locator("#favoritesOnly").check()
    page.locator("#filter").select_option("几何变换")
    expect(rows).to_have_count(0)
    page.locator("#filter").select_option("滤波与增强")
    expect(rows).to_have_count(1)
    page.locator("#galleryOpen").click()
    gallery_search = page.locator("#galleryQuery")
    grid = page.locator("#galleryGrid article")
    expect(gallery_search).to_have_value(q)
    expect(page.locator("#galleryFavoritesOnly")).to_be_checked()
    expect(page.locator("#galleryCategory")).to_have_value("滤波与增强")
    expect(grid).to_have_count(1)
    expect(grid).to_have_attribute("data-card", "gaussian")

    page.locator("#galleryFavoritesOnly").uncheck()
    page.locator('[data-group="形态学"]').click()
    gallery_search.fill("顶帽 mode=顶帽")
    expect(grid).to_have_count(1)
    top_hat = grid.get_attribute("data-card")
    expect(grid.locator("img.galleryOutput")).to_be_visible()
    gallery_search.fill("mode=闭运算 结构元素")
    expect(grid).to_have_count(1)
    assert grid.get_attribute("data-card") != top_hat
    expect(grid.locator("img.galleryOutput")).to_be_visible()
    gallery_search.fill("mode=不存在")
    expect(grid).to_have_count(0)
    expect(page.locator("#galleryStatus")).to_contain_text("没有匹配项")
    gallery_search.fill("")
    expect(grid).to_have_count(6)  # first page of the seven morphology variants
    expect(page.locator("#galleryCount")).to_contain_text("7 张对照")
    page.locator("#galleryExit").click()
    expect(search).to_have_value(q)
    page.locator("#favoritesOnly").uncheck()
    page.locator("#filter").select_option("")
    search.fill("cv2.nonexistentFunction 不存在")
    expect(rows).to_have_count(0)
    expect(page.locator("#library")).to_contain_text("没有匹配的算子")
    search.fill(" 　 ")
    expect(rows).to_have_count(original_count)
    assert page.locator("#script").text_content() == original_code
    # Parameter-key discovery is intentional: invert matches the threshold
    # parameter as well as the inversion operator. Select by operator identity.
    search.fill("invert")
    expect(rows.locator('[data-library-focus="choose:binary"]')).to_be_visible()
    expect(rows.locator('[data-library-focus="choose:invert"]')).to_be_visible()
    rows.locator('[data-library-focus="choose:invert"]').click()
    expect(page.locator("#title")).to_have_text("反色")
    expect(page.locator("#download")).to_be_enabled()
    assert page.evaluate("steps[selected].op") == "invert"
    assert not errors, errors
    print(
        f"Workbench and gallery search, filters, keyboard, live variants: {original_count} operators OK"
    )


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ["CHROMIUM_PATH"], args=["--no-sandbox"]
        )
        verify(browser.new_page(viewport={"width": 1200, "height": 850}))
        browser.close()
