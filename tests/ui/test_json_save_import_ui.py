"""Browser tests for the JSON save/import round-trip.

* SHIFT+click on the save button writes the generation parameters as a
  numbered .json sidecar instead of the PNG (a plain click still saves
  the image); CTRL+S saves the image, CTRL+SHIFT+S the parameters;
* dropping such a .json onto the prompt field applies its parameters to
  the controls (like a PNG metadata import) without touching the canvas.
"""

import json

from conftest import wait_until


def _open(page, base):
    page.goto(base)
    page.wait_for_function("brushNames.length >= 1")


def _generate(page, prompt):
    page.fill("#prompt", prompt)
    page.fill("#seed", "42")
    page.fill("#steps", "7")
    page.click("#btn-generate")
    page.wait_for_function(
        "document.getElementById('status-line').textContent.startsWith('Completed')",
        timeout=20000)


def _status(page):
    return page.text_content("#status-line")


def _drop_file(page, selector, content: str, name: str, mime: str):
    page.evaluate(
        """async ([sel, text, name, mime]) => {
            const dt = new DataTransfer();
            dt.items.add(new File([text], name, {type: mime}));
            const el = document.querySelector(sel);
            el.dispatchEvent(new DragEvent("dragover",
                {dataTransfer: dt, bubbles: true, cancelable: true}));
            el.dispatchEvent(new DragEvent("drop",
                {dataTransfer: dt, bubbles: true, cancelable: true}));
        }""",
        [selector, content, name, mime],
    )


def test_shift_click_save_writes_json_sidecar(page, server):
    base, root = server
    _open(page, base)
    _generate(page, "ui json save")

    page.click("#btn-save", modifiers=["Shift"])
    assert wait_until(
        lambda: (_status(page) or "").startswith("Saved 1-ui-json-save.json"))
    out = root / "output" / "1-ui-json-save.json"
    assert out.is_file()
    meta = json.loads(out.read_text(encoding="utf-8"))
    assert meta["prompt"] == "ui json save"
    assert meta["seed"] == 42
    assert meta["steps"] == 7
    # the image itself was not written
    assert not (root / "output" / "1-ui-json-save.png").exists()

    # a plain click still saves the PNG
    page.click("#btn-save")
    assert wait_until(
        lambda: (_status(page) or "").startswith("Saved 2-ui-json-save.png"))
    assert (root / "output" / "2-ui-json-save.png").is_file()


def test_save_hotkeys_png_and_json(page, server):
    """CTRL+S saves the image, CTRL+SHIFT+S the parameters (the hotkeys
    pass the flag explicitly, so they work regardless of focus)."""
    base, root = server
    _open(page, base)
    _generate(page, "hotkey save")
    page.locator("#canvas-holder").click()  # make sure no field has focus

    page.keyboard.press("Control+s")
    assert wait_until(
        lambda: (_status(page) or "").startswith("Saved 1-hotkey-save.png"))
    assert (root / "output" / "1-hotkey-save.png").is_file()

    page.keyboard.press("Control+Shift+s")
    assert wait_until(
        lambda: (_status(page) or "").startswith("Saved 2-hotkey-save.json"))
    assert (root / "output" / "2-hotkey-save.json").is_file()


def test_drop_json_on_prompt_imports_parameters(page, server):
    base, root = server
    _open(page, base)
    params = {
        "format": "imagagen",
        "prompt": "from json",
        "negative_prompt": "json negative",
        "steps": 13, "cfg": 5.5, "seed": 99,
        "width": 64, "height": 64,
        "model": "mock/mock.safetensors",
    }
    _drop_file(page, "#prompt", json.dumps(params), "params.json",
               "application/json")
    assert wait_until(
        lambda: (_status(page) or "").startswith("Imported parameters from params.json"))
    assert page.input_value("#prompt") == "from json"
    assert page.input_value("#negative") == "json negative"
    assert page.input_value("#steps") == "13"
    assert page.input_value("#seed") == "99"
    assert page.input_value("#width") == "64"
    # the canvas stayed empty (a JSON file carries no image)
    assert page.evaluate("view.has") is False


def test_drop_json_on_negative_prompt_also_imports(page, server):
    base, root = server
    _open(page, base)
    params = {"format": "imagagen", "prompt": "neg drop", "seed": 5}
    _drop_file(page, "#negative", json.dumps(params), "p.json",
               "application/json")
    assert wait_until(
        lambda: (_status(page) or "").startswith("Imported parameters from p.json"))
    assert page.input_value("#prompt") == "neg drop"
    assert page.input_value("#seed") == "5"
