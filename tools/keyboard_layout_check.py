"""Real keyboard navigation across re-rendered controls on three viewport sizes."""

import json
import os
import shutil

from playwright.sync_api import expect, sync_playwright

URL = os.getenv("LAB_URL", "http://127.0.0.1:8765")


def check(browser, width, height):
    page = browser.new_page(viewport={"width": width, "height": height})
    page.set_default_timeout(15000)
    try:
        page.goto(URL)
        expect(page.locator("#download")).to_be_enabled()
        search = page.locator("#search")
        search.fill("GaussianBlur")
        expect(search).to_be_focused()
        row = page.locator('[data-library-focus="choose:gaussian"]').locator("..")
        choose, add, favorite = [row.locator("button").nth(i) for i in range(3)]
        choose.focus()
        page.keyboard.press("Space")
        expect(choose).to_be_focused()
        page.keyboard.press("Tab")
        expect(add).to_be_focused()
        page.keyboard.press("Enter")
        expect(add).to_be_focused()
        page.keyboard.press("Tab")
        expect(favorite).to_be_focused()
        expect(page.locator("#steps button")).to_have_count(2)

        # A scrolling strip, including a disabled step: Tab must advance to
        # its real neighbor, not restart at the first card when selection redraws.
        step = {"op": "grayscale", "enabled": False, "params": {}}
        page.set_input_files(
            "#json",
            {
                "name": "steps.json",
                "mimeType": "application/json",
                "buffer": json.dumps({"version": 1, "steps": [step] * 16}).encode(),
            },
        )
        cards = page.locator("#steps button")
        expect(cards).to_have_count(16)
        expect(page.locator("#download")).to_be_enabled()
        strip = page.locator("#steps")
        assert strip.evaluate("e => e.scrollWidth > e.clientWidth")
        cards.nth(12).focus()
        page.keyboard.press("Enter")
        expect(cards.nth(12)).to_be_focused()
        expect(cards.nth(12)).to_have_attribute("aria-current", "step")
        expect(strip.locator("[aria-current]")).to_have_count(1)
        assert cards.nth(12).evaluate("""e => {
          const c = e.getBoundingClientRect(), p = e.parentNode.getBoundingClientRect();
          return c.left >= p.left - 1 && c.right <= p.right + 1;
        }""")
        page.keyboard.press("Tab")
        expect(cards.nth(13)).to_be_focused()
        page.keyboard.press("Space")
        expect(cards.nth(13)).to_be_focused()
        # Controls outside the rebuilt lists keep their own focus.
        forward = page.locator("#right")
        forward.focus()
        page.keyboard.press("Enter")
        expect(forward).to_be_focused()
        expect(cards.nth(14)).to_have_attribute("aria-current", "step")
        shelf = page.locator("#openShelf")
        shelf.focus()
        page.keyboard.press("Enter")
        expect(page.locator("dialog[open]")).to_be_visible()
        page.keyboard.press("Escape")
        expect(shelf).to_be_focused()
        assert page.evaluate(
            "document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1"
        )
    finally:
        page.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM_PATH") or shutil.which("chromium"),
            args=["--no-sandbox"],
        )
        for viewport in ((1366, 768), (1024, 768), (390, 844)):
            check(browser, *viewport)
            print(
                f"{viewport}: library and 16-step keyboard focus, scroll and dialog return OK"
            )
        browser.close()
