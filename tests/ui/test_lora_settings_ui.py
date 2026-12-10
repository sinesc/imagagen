"""Browser tests for the LoRA configuration UI (Chromium via Playwright).

Covers the "LoRA configuration" dialog (manage list + edit dialog), the
settings .json next to the .safetensors, and the preferred-weight default
when a LoRA is selected in the generation form. Uses the mock-backend
server in a temp root.
"""
import json
import re

from conftest import combo_open, combo_pick


def _seed_lora(root, name="DMD", weight=0.7, with_json=True):
    d = root / "loras" / "sdxl"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.safetensors").write_bytes(b"")
    if with_json:
        (d / f"{name}.json").write_text(json.dumps({
            "description": "forge desc", "sd version": "SDXL",
            "activation text": "act", "optional activation text": "opt, 8k",
            "preferred weight": weight,
            "negative text": "neg", "notes": "note",
        }))
    return d / f"{name}.json"


def _lora_label(page, body, pattern):
    """The edit-LoRA dialog label whose caption starts with `pattern` (the
    plain and the optional activation text are told apart by their exact
    caption, because :has-text() would match both)."""
    return page.locator(f"{body} label").filter(
        has_text=re.compile(pattern, re.I))


def _lora_field(page, body, pattern):
    return _lora_label(page, body, pattern).locator(
        "textarea, input").input_value()


def _set_lora_field(page, body, pattern, value):
    _lora_label(page, body, pattern).locator("textarea, input").fill(value)


def test_lora_settings_ui(page, server):
    base, root = server
    jpath = _seed_lora(root)
    _seed_lora(root, "NOCFG", with_json=False)  # no settings .json
    page.goto(base)
    page.wait_for_function(
        "state.loras.includes('DMD') && !!state.loraSettings['DMD']"
    )

    # a new row starts at the default weight (0.8) before a LoRA is picked
    page.click("#lora-add")
    assert page.locator(".lora-weight").input_value() == "0.8"
    # selecting a LoRA defaults the weight to its preferred weight
    combo_pick(page, page.locator(".lora-row .lora-name"), "DMD")
    assert page.locator(".lora-weight").input_value() == "0.7"

    # the manage dialog: one row per LoRA with an edit button and the
    # +/- list-selection buttons (no delete, no "+ New LoRA")
    page.click("#lora-manage")
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'LoRA configuration'"
    )
    row = page.locator(
        "#dialog-body .preset-manage-row:has-text('DMD')"
    )
    assert row.count() == 1
    assert "DMD" in row.locator(".preset-manage-name").text_content()
    assert row.locator("button").count() == 3
    assert row.locator("button").first.get_attribute("title") == "edit"

    # a LoRA without a settings .json defaults its preferred weight to 0.8
    page.locator(
        "#dialog-body .preset-manage-row:has-text('NOCFG') button"
    ).first.click()
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'Edit LoRA'"
    )
    body = "#dialog-body .style-dialog"
    assert page.locator(
        f"{body} label:has-text('preferred weight') input"
    ).input_value() == "0.8"
    # without a settings .json the optional activation text is empty too
    assert _lora_field(page, body, r"^Optional LoRA activation text") == ""
    page.locator("#dialog-cancel").click()  # close the edit dialog
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'LoRA configuration'"
    )

    # the edit dialog: prefilled fields, readonly name, no delete anywhere
    row.locator("button").first.click()
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'Edit LoRA'"
    )
    body = "#dialog-body .style-dialog"
    name_in = page.locator(f"{body} label:has-text('name') input")
    assert name_in.input_value() == "DMD"
    assert name_in.is_disabled() or name_in.get_attribute("readonly") is not None
    page.locator(
        f"{body} label:has-text('description') textarea"
    ).wait_for(timeout=500)
    assert page.locator(
        f"{body} label:has-text('description') textarea"
    ).input_value() == "forge desc"
    assert page.locator(f"{body} label:has-text('preferred weight') input").input_value() == "0.7"
    # "Activation text" (Forge, always applied) and the imagagen-only
    # "Optional LoRA activation text" (toggleable prompt tags) are separate
    assert _lora_field(page, body, r"^Activation text") == "act"
    assert _lora_field(page, body, r"^Optional LoRA activation text") == "opt, 8k"
    assert page.locator(f"{body} label:has-text('negative text') textarea").input_value() == "neg"
    assert page.locator(f"{body} label:has-text('notes') textarea").input_value() == "note"

    # save: writes the .json next to the .safetensors, preserving unknown
    # extra fields like "sd version"
    page.locator(f"{body} label:has-text('description') textarea").fill("edited")
    page.locator(f"{body} label:has-text('preferred weight') input").fill("0.35")
    _set_lora_field(page, body, r"^Optional LoRA activation text",
                    "opt edited")
    page.click("#dialog-ok")
    # saving returns to the management list dialog
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'LoRA configuration'",
        timeout=5000,
    )
    data = json.loads(jpath.read_text())
    assert data["description"] == "edited"
    assert data["preferred weight"] == 0.35
    assert data["activation text"] == "act"  # untouched by the edit above
    assert data["optional activation text"] == "opt edited"
    assert data["sd version"] == "SDXL"

    # the fresh preferred weight is used for new selections
    page.click("#dialog-ok")  # Close the manage dialog
    page.wait_for_function("document.getElementById('dialog').hidden === true")
    page.locator(".lora-row .lora-rm").click()
    page.click("#lora-add")
    combo_pick(page, page.locator(".lora-row .lora-name"), "DMD")
    assert page.locator(".lora-weight").input_value() == "0.35"


def test_lora_manage_add_remove_from_selection(page, server):
    """The +/- buttons on a LoRA configuration row add/remove the LoRA in
    the main form's list; adding a listed / removing an unlisted LoRA is a
    no-op."""
    base, root = server
    _seed_lora(root, "DMD", weight=0.7)
    page.goto(base)
    page.wait_for_function("state.loras.includes('DMD')")
    assert page.evaluate("getLoras()") == []
    page.click("#lora-manage")
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'LoRA configuration'"
    )
    btns = page.locator(
        "#dialog-body .preset-manage-row:has-text('DMD') button"
    )
    assert btns.count() == 3
    btns.nth(1).click()  # +
    # the row is in the main list, with the preferred weight as default
    assert page.evaluate("getLoras()") == [["DMD", 0.7, True]]
    btns.nth(1).click()  # + again: no effect
    assert page.locator("#loras .lora-row").count() == 1
    btns.nth(2).click()  # -
    assert page.evaluate("getLoras()") == []
    btns.nth(2).click()  # - again: no effect
    assert page.evaluate("getLoras()") == []


def test_lora_manage_list_matches_dropdown_order(page, server):
    """The "LoRA configuration" list reads in the same order as the LoRA
    dropdowns: case-insensitive, bare names before subdirectory names. The
    server's file order used to be a case-sensitive sort, so "Beta" listed
    above "alpha" in the dialog while the dropdown showed the reverse."""
    base, root = server
    for rel in ["beta", "Alpha", "delta", "sub/Gamma"]:
        p = root / "loras" / "sdxl" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(".safetensors").write_bytes(b"")
    page.goto(base)
    page.wait_for_function("state.loras.length === 4")
    # the server's own order is already case-insensitive
    assert page.evaluate("state.loras") == ["Alpha", "beta", "delta", "sub/Gamma"]

    page.click("#lora-add")
    combo_open(page, page.locator(".lora-row .lora-name"))
    dropdown = page.eval_on_selector_all(
        ".lora-row .combo-list.open .combo-item",
        "els => els.map((e) => e.dataset.value)")

    page.click("#lora-manage")
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'LoRA configuration'"
    )
    rows = page.eval_on_selector_all(
        "#dialog-body .preset-manage-name", "els => els.map((e) => e.textContent)")
    assert rows == ["Alpha", "beta", "delta", "sub/Gamma"]
    assert rows == dropdown
