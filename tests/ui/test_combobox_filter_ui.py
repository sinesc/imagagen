"""Combobox filter UX: clicking the box selects the current text.

The searchable combobox keeps its current option's text in a text input.
Clicking it opens the list AND selects that text, so the first typed
character replaces the selection instead of appending to it - a filter typed
after a pick would otherwise never match anything. Escape restores the text.
"""

import json

from conftest import combo_open, combo_pick


def _seed_presets(root):
    # preset files are named by the *sanitized* (lowercased) name
    for name in ("Alpha", "Beta"):
        p = root / "user" / "presets" / f"{name.lower()}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"name": name, "controls": {}}), "utf-8")


def _items(page, root):
    """The OPEN list's entries (headers included) without re-opening it."""
    return root.locator(".combo-list > li").evaluate_all(
        "els => els.map(e => e.textContent)")


def test_click_selects_the_current_text(page, server):
    base, _ = server
    page.goto(base)
    page.wait_for_function("brushNames.length >= 1 && state.entries.length >= 1")
    inp = page.locator("#model .combo-input")
    text = "Mock Model (default)"
    assert inp.input_value() == text

    inp.click()
    page.locator("#model .combo-list.open").wait_for(timeout=500)
    assert inp.evaluate("el => [el.selectionStart, el.selectionEnd, el.value]") == [
        0, len(text), text]

    # typing replaces the selection, so the filter is exactly what was typed
    page.keyboard.type("Mock")
    assert inp.input_value() == "Mock"
    assert _items(page, page.locator("#model")) == [text]

    # Escape restores the full text and closes the list
    page.keyboard.press("Escape")
    assert inp.input_value() == text
    assert page.locator("#model .combo-list.open").count() == 0


def test_typing_after_a_pick_filters_instead_of_appending(page, server):
    base, root = server
    _seed_presets(root)
    page.goto(base)
    page.wait_for_function("brushNames.length >= 1 && state.presets.length === 2")
    combo_pick(page, page.locator("#preset"), "Alpha")
    assert page.evaluate("document.getElementById('preset').value") == "Alpha"

    # combo_open() absorbs the 250 ms ghost-click guard the pick above armed
    combo_open(page, page.locator("#preset"))
    inp = page.locator("#preset .combo-input")
    assert inp.evaluate("el => [el.selectionStart, el.selectionEnd]") == [0, 5]
    page.keyboard.type("beta")
    assert inp.input_value() == "beta"
    assert _items(page, page.locator("#preset")) == ["Beta"]

    # the filtered entry is still pickable
    page.locator("#preset .combo-item[data-value='Beta']").click()
    assert page.evaluate("document.getElementById('preset').value") == "Beta"


def test_clicking_an_empty_box_selects_nothing(page, server):
    base, _ = server
    page.goto(base)
    page.wait_for_function("brushNames.length >= 1")
    page.click("#lora-add")  # a new row opens its (empty) dropdown itself
    inp = page.locator(".lora-row .lora-name .combo-input")
    assert inp.input_value() == ""
    inp.click()
    page.locator(".lora-row .lora-name .combo-list.open").wait_for(timeout=500)
    assert inp.evaluate("el => [el.selectionStart, el.selectionEnd]") == [0, 0]
