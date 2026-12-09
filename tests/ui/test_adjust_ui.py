"""Browser tests for the Adjust tool (Chromium via Playwright).

Covers toolbar wiring + hotkey, the live canvas preview (including the
undimmed backdrop that makes it usable), the resulting thumbnails and the
ui-state persistence of the dialog settings."""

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


def _set_slider(page, key, value):
    """Move a dialog slider and fire the `input` event the dialog listens to."""
    page.evaluate(
        """([key, v]) => {
            const el = document.querySelector(`.adj-${key}`);
            el.value = String(v);
            el.dispatchEvent(new Event('input'));
        }""",
        [key, value],
    )


def _canvas_px(base, x=0, y=0):
    with httpx.Client(base_url=base, timeout=10) as c:
        img = Image.open(io.BytesIO(c.get("/api/canvas.png").content))
        return img.getpixel((x, y))


def _preview_px(page):
    return page.evaluate(
        """() => { const d = view.adjust.getContext('2d')
                       .getImageData(0, 0, 1, 1).data;
                   return [d[0], d[1], d[2]]; }"""
    )


def test_adjust_button_and_hotkey(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)

    page.click("#btn-adjust")
    assert wait_until(lambda: page.locator("#dialog-title").text_content() == "Adjust")
    page.click("#dialog-cancel")
    assert wait_until(lambda: page.locator("#dialog").is_hidden())

    page.keyboard.press("a")
    assert wait_until(lambda: page.locator("#dialog-title").text_content() == "Adjust")
    page.click("#dialog-cancel")


def test_adjust_dialog_has_no_dimmed_backdrop(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    page.click("#btn-adjust")
    assert wait_until(lambda: page.evaluate(
        """() => document.getElementById('dialog').classList.contains('live')
               && getComputedStyle(document.getElementById('dialog'))
                    .backgroundColor === 'rgba(0, 0, 0, 0)'"""))
    # another dialog must not inherit the transparent backdrop
    page.click("#dialog-cancel")
    page.click("#btn-resize")
    assert wait_until(lambda: page.evaluate(
        """() => !document.getElementById('dialog').classList.contains('live')
               && getComputedStyle(document.getElementById('dialog'))
                    .backgroundColor !== 'rgba(0, 0, 0, 0)'"""))
    page.click("#dialog-cancel")


def test_adjust_live_preview_updates_and_clears(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    page.click("#btn-adjust")

    _set_slider(page, "brightness", 2)
    assert wait_until(lambda: page.evaluate("view.adjust !== null"))
    assert wait_until(lambda: max(abs(a - b) for a, b in
                                  zip(_preview_px(page), [40, 60, 80],
                                      strict=True)) <= 1)
    # the value label follows the slider
    assert page.evaluate(
        "() => document.querySelector('.adj-brightness').parentElement.textContent"
    ).count("2.00") == 1

    # Cancel drops the preview without touching the image or the strip
    page.click("#dialog-cancel")
    assert wait_until(lambda: page.evaluate("view.adjust === null"))
    assert page.locator("#thumbs img").count() == 0
    assert _canvas_px(base) == BG


def test_adjust_reset_restores_neutral(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    page.click("#btn-adjust")
    _set_slider(page, "saturation", 0)
    assert wait_until(lambda: page.evaluate("view.adjust !== null"))
    assert wait_until(lambda: len(set(_preview_px(page))) == 1)  # grey

    page.click(".adj-reset")
    assert wait_until(lambda: page.evaluate(
        """() => document.querySelector('.adj-brightness').value === '1'
               && document.querySelector('.adj-saturation').value === '1'
               && document.querySelector('.adj-temperature').value === '0'"""))
    assert wait_until(lambda: max(abs(a - b) for a, b in
                                  zip(_preview_px(page), BG, strict=True)) <= 1)


def test_adjust_confirm_creates_thumbnail(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    page.click("#btn-adjust")
    _set_slider(page, "brightness", 2)
    assert wait_until(lambda: page.evaluate("view.adjust !== null"))
    page.click("#dialog-ok")

    assert wait_until(lambda: _canvas_px(base) == (40, 60, 80))
    assert wait_until(lambda: page.locator("#thumbs img").count() == 2)
    imgs = page.locator("#thumbs img")
    # the adjust result is the selected thumbnail, the source stays restorable
    assert wait_until(lambda: "selected" in (imgs.nth(1).get_attribute("class") or ""))
    assert "adjusted image" in (imgs.nth(1).get_attribute("title") or "")
    assert "adjusted image" in (imgs.nth(0).get_attribute("title") or "")
    assert page.evaluate("view.adjust === null")


def test_adjust_state_persists(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    page.click("#btn-adjust")
    _set_slider(page, "brightness", 1.5)
    _set_slider(page, "temperature", -40)
    page.click("#dialog-ok")
    assert wait_until(lambda: page.locator("#dialog").is_hidden())

    page.reload()
    page.wait_for_function("brushNames.length >= 1")
    page.click("#btn-adjust")
    assert wait_until(lambda: page.input_value(".adj-brightness") == "1.5")
    assert page.input_value(".adj-temperature") == "-40"
