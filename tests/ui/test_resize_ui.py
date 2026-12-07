"""Browser tests for the Resize tool (Chromium via Playwright).

Covers toolbar wiring, the dialog, scaling-mode enable/disable, the
resulting thumbnail behavior and ui-state persistence."""

import io

import httpx
from conftest import set_canvas, wait_until
from PIL import Image

BG = (20, 30, 40)


def _open(page, base):
    page.goto(base)
    page.wait_for_function("brushNames.length >= 1")


def _show(page, base, w=200, h=150):
    set_canvas(base, w, h, BG)
    page.evaluate("viewRefresh()")
    page.wait_for_function("document.getElementById('canvas').hidden === false")


def _canvas_size(base):
    with httpx.Client(base_url=base, timeout=10) as c:
        r = c.get("/api/canvas.png")
        if r.status_code == 404:
            return None
        return Image.open(io.BytesIO(r.content)).size


def test_resize_button_and_hotkey(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)

    page.click("#btn-resize")
    assert wait_until(lambda: page.locator("#dialog-title").text_content() == "Resize")
    page.click("#dialog-cancel")
    assert wait_until(lambda: page.locator("#dialog").is_hidden())

    page.keyboard.press("i")
    assert wait_until(lambda: page.locator("#dialog-title").text_content() == "Resize")


def test_resize_dialog_fit_block_toggles(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    page.click("#btn-resize")

    # fit block controls exist and start enabled (default scaling=cover so disabled)
    assert page.evaluate("document.querySelector('.res-offset').disabled")
    assert page.evaluate("document.querySelector('.res-color').disabled")

    page.select_option(".res-scaling", "fit")
    assert wait_until(lambda: not page.evaluate("document.querySelector('.res-offset').disabled"))
    assert not page.evaluate("document.querySelector('.res-color').disabled")


def test_resize_fit_creates_thumbnail(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)  # 200x150
    page.click("#btn-resize")

    page.fill(".res-width", "512")
    page.fill(".res-height", "512")
    page.select_option(".res-scaling", "cover")
    page.click("#dialog-ok")

    assert wait_until(lambda: _canvas_size(base) == (512, 512))
    assert wait_until(lambda: page.locator("#thumbs img").count() == 2)
    imgs = page.locator("#thumbs img")
    # the resize result is the selected thumbnail
    assert wait_until(lambda: "selected" in (imgs.nth(1).get_attribute("class") or ""))


def test_resize_dialog_state_persists(page, server):
    base, tmp = server
    _open(page, base)
    _show(page, base)
    page.click("#btn-resize")

    page.fill(".res-width", "333")
    page.fill(".res-height", "444")
    page.select_option(".res-scaling", "fit")
    page.click(".res-auto")
    page.evaluate("document.querySelector('.res-offset').value = '-50'")
    page.click("#dialog-ok")
    assert wait_until(lambda: page.locator("#dialog").is_hidden())

    # reload: the persisted settings should be restored
    page.reload()
    page.wait_for_function("brushNames.length >= 1")
    page.click("#btn-resize")
    assert wait_until(lambda: page.input_value(".res-width") == "333")
    assert page.input_value(".res-height") == "444"
    assert page.input_value(".res-scaling") == "fit"
    assert page.evaluate("document.querySelector('.res-auto').checked")
    assert page.input_value(".res-offset") == "-50"
