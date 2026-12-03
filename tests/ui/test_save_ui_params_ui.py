"""Browser test for the JSON button right of the negative prompt.

The button snapshots the CURRENT UI settings as a .json parameters file
(the same format as the SHIFT+click save sidecar) without generating, and
it sits in the negative prompt's row to the right of the textarea.
"""

import json

from conftest import wait_until


def _open(page, base):
    page.goto(base)
    page.wait_for_function("brushNames.length >= 1")


def _status(page):
    return page.text_content("#status-line")


def test_save_ui_params_button(page, server):
    base, root = server
    _open(page, base)
    page.fill("#prompt", "ui params button")
    page.fill("#negative", "blurry, noisy")
    page.fill("#seed", "42")
    page.fill("#steps", "7")
    page.click("#btn-save-params")

    assert wait_until(
        lambda: (_status(page) or "").startswith("Saved 1-ui-params-button.json"))
    out = root / "output" / "1-ui-params-button.json"
    assert out.is_file()
    meta = json.loads(out.read_text(encoding="utf-8"))
    assert meta["format"] == "imagagen"
    assert meta["prompt"] == "ui params button"
    assert meta["negative_prompt"] == "blurry, noisy"
    assert meta["seed"] == 42
    assert meta["steps"] == 7
    # no image was generated/saved
    assert not (root / "output" / "1-ui-params-button.png").exists()


def test_save_ui_params_button_layout(page, server):
    """The button shares the negative prompt's row, right of the textarea,
    which gives up the horizontal space."""
    base, _ = server
    _open(page, base)
    btn = page.locator("#btn-save-params").bounding_box()
    neg = page.locator("#negative").bounding_box()
    assert btn and neg
    # right of the textarea, vertically on the same row
    assert btn["x"] >= neg["x"] + neg["width"]
    assert abs((btn["y"] + btn["height"] / 2) - (neg["y"] + neg["height"] / 2)) < 8
