"""Check operator favorites in Chromium against a running local workbench."""

import json
import os
import shutil
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

URL = os.getenv("LAB_URL", "http://127.0.0.1:8765")
KEY = "cv-lab-favorite-ops-v1"


def verify(page):
    errors, requests = [], []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("request", lambda req: requests.append(req.url))

    def load():
        page.goto(URL)
        expect(page.locator("#download")).to_be_enabled()

    def exported_recipe():
        with page.expect_download() as dl:
            page.locator("#save").click()
        return json.loads(Path(dl.value.path()).read_bytes())

    def star(title):
        return page.get_by_role("button", name="收藏：" + title, exact=True)

    load()
    only = page.get_by_role("checkbox", name="只看收藏")
    search = page.locator("#search")
    rows = page.locator("#library > div")
    notice = page.locator("#library p")
    original = exported_recipe()
    original_code = page.locator("#script").text_content()
    start = len(requests)
    only.check()
    expect(notice).to_contain_text("还没有收藏")
    only.uncheck()
    star("高斯模糊").focus()
    page.keyboard.press("Space")
    expect(star("高斯模糊")).to_be_focused()
    expect(star("高斯模糊")).to_have_attribute("aria-pressed", "true")
    star("镜像翻转").click()
    only.check()
    expect(rows).to_have_count(2)
    search.fill("GaussianBlur")
    expect(rows).to_have_count(1)
    page.locator("#filter").select_option(label="几何变换")
    expect(notice).to_contain_text("当前筛选下没有收藏")
    search.fill("")
    expect(rows).to_have_count(1)
    expect(star("镜像翻转")).to_be_visible()
    assert exported_recipe() == original
    assert page.locator("#script").text_content() == original_code
    assert not any("/api/" in url for url in requests[start:])

    load()
    only.check()
    expect(rows).to_have_count(2)
    star("镜像翻转").click()
    expect(star("高斯模糊")).to_be_focused()
    rows.locator("button").first.click()  # ordinary replacement still works
    expect(page.locator("#title")).to_have_text("高斯模糊")
    expect(page.locator("#download")).to_be_enabled()
    replaced = exported_recipe()
    assert [s["op"] for s in replaced["steps"]] == ["gaussian"]
    star("高斯模糊").click()
    expect(only).to_be_focused()
    expect(notice).to_contain_text("还没有收藏")
    assert exported_recipe() == replaced
    load()
    only.check()
    expect(rows).to_have_count(0)

    # The gallery shares IDs with the workbench, including grouped card variants.
    only.uncheck()
    page.locator("#galleryOpen").click()
    grid = page.locator("#galleryGrid")
    gallery_only = page.locator("#galleryFavoritesOnly")
    page.locator('[data-group="形态学"]').click()
    buttons = grid.locator(".op-favorite")
    expect(buttons).to_have_count(6)
    buttons.first.click()
    expect(grid.locator('.op-favorite[aria-pressed="true"]')).to_have_count(6)
    assert page.evaluate("k => JSON.parse(localStorage.getItem(k))", KEY) == [
        "morphology"
    ]
    gallery_only.check()
    expect(page.locator("#galleryCount")).to_have_text("7 张对照")
    page.locator("#galleryNext").click()
    expect(page.locator("#galleryPage")).to_have_text("2 / 2")
    expect(buttons).to_have_count(1)
    with page.expect_popup() as opened:
        grid.locator('a[href*="demo="]').click()
    other = opened.value
    expect(other.locator("#download")).to_be_enabled()
    other.locator("#favoritesOnly").check()
    other_star = other.locator('#library [data-favorite="morphology"]')
    expect(other_star).to_have_attribute("aria-pressed", "true")
    expect(other.locator("#field-mode")).to_have_value("黑帽")
    other_star.click()
    expect(page.locator("#galleryPage")).to_have_text("1 / 1")
    expect(buttons).to_have_count(0)
    expect(page.locator("#galleryStatus")).to_contain_text("还没有收藏")
    other.close()
    gallery_only.uncheck()
    page.locator('[data-group=""]').click()
    page.locator("#galleryQuery").fill("GaussianBlur")
    gallery_star = grid.locator('[data-favorite="gaussian"]')
    gallery_star.click()
    gallery_only.check()
    page.locator("#galleryCategory").select_option(label="几何变换")
    expect(page.locator("#galleryStatus")).to_contain_text("当前筛选下没有收藏")
    page.locator("#galleryCategory").select_option("")
    expect(grid.locator("article")).to_have_count(1)
    page.locator("#galleryExit").click()
    expect(star("高斯模糊")).to_have_attribute("aria-pressed", "true")
    assert exported_recipe() == original
    load()
    only.check()
    page.locator("#galleryOpen").click()
    expect(gallery_only).to_be_checked()
    expect(gallery_star).to_have_attribute("aria-pressed", "true")
    expect(grid.locator("article")).to_have_count(1)
    gallery_star.click()
    expect(gallery_only).to_be_focused()
    expect(buttons).to_have_count(0)
    page.locator("#galleryExit").click()
    expect(notice).to_contain_text("还没有收藏")
    assert exported_recipe() == original
    print(
        "Gallery: variant-level display / operator-only ID, paging clamp, separate sample "
        "and tab sync, composable filters, reload, focus and unchanged recipe: OK"
    )

    # Wrong JSON, wrong shape and obsolete IDs should not poison startup.
    for value in ("{", "{}", '[null,1,"old-removed-id"]'):
        page.evaluate("([k,v]) => localStorage.setItem(k,v)", [KEY, value])
        load()
        only.check()
        expect(notice).to_contain_text("还没有收藏")
        expect(page.locator("#steps button")).to_have_count(1)

    page.add_init_script("""Object.defineProperty(window, "localStorage", {
        get() { throw new DOMException("blocked", "SecurityError"); }
    })""")
    load()
    star("高斯模糊").click()
    expect(page.locator("#favoriteStorageNote")).to_be_visible()
    only.check()
    expect(rows).to_have_count(1)
    star("高斯模糊").click()
    expect(notice).to_contain_text("还没有收藏")
    page.locator("#galleryOpen").click()
    expect(page.locator("#galleryFavoriteStorageNote")).to_be_visible()
    gallery_only.uncheck()
    page.locator("#galleryQuery").fill("GaussianBlur")
    gallery_star.click()
    gallery_only.check()
    expect(gallery_star).to_have_attribute("aria-pressed", "true")
    page.locator("#galleryExit").click()
    expect(rows).to_have_count(1)
    assert exported_recipe() == original
    assert not errors, errors
    assert all(
        urlsplit(url).netloc == urlsplit(URL).netloc
        for url in requests
        if url.startswith(("http://", "https://"))
    )
    print(
        "Favorites: keyboard, search + category, reload, removal, default recipe/code "
        "unchanged, replacement, malformed/blocked storage, local-only: OK"
    )


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        page = browser.new_page(viewport={"width": 1100, "height": 800})
        verify(page)
        browser.close()
