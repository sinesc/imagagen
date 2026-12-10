"""Browser tests for the 0-3 star ratings (checkpoints and LoRAs).

Covers the rating dropdowns of the "Model configuration" and "Edit LoRA"
dialogs and how the stars show up in the main UI: the option list colours only
its star span, the closed combobox field stays plain text and carries the
rating in its tooltip instead, and the LoRA manage list shows the stars.
Uses the mock-backend server in a temp root.
"""

import json

from conftest import combo_items, combo_open, combo_pick, manage_rows

STAR = "★"
RED = "rgb(224, 108, 90)"     # .rating-1
ORANGE = "rgb(224, 163, 61)"  # .rating-2
LIME = "rgb(126, 201, 90)"    # .rating-3


def _seed_lora(root, name="DMD", description=None):
    d = root / "loras" / "sdxl"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.safetensors").write_bytes(b"")
    j = d / f"{name}.json"
    if description is not None:
        j.write_text(json.dumps({"description": description}))
    return j


def _open(page, base, extra="state.entries.length >= 1"):
    page.goto(base)
    page.wait_for_function("brushNames.length >= 1")
    page.wait_for_function(extra)


def _star_state(item):
    """(star class, star colour, item colour) of a combobox item."""
    return item.evaluate(
        """el => {
            const s = el.querySelector('.combo-stars');
            return [s ? s.className : null,
                    s ? getComputedStyle(s).color : null,
                    getComputedStyle(el).color];
        }"""
    )


def _rate_checkpoint(page, value):
    page.click("#cfg-edit")
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'Model configuration'"
    )
    rating = page.locator("#dialog-body .cfg-rating")
    rating.select_option(str(value))
    page.click("#dialog-ok")
    page.wait_for_function(
        f"state.entries.some((e) => e.rating === {value})", timeout=5000
    )


# ---------------- LoRAs ----------------


def test_lora_rating_stars_in_the_dropdown(page, server):
    base, root = server
    jpath = _seed_lora(root, description="forge desc")
    _open(page, base, "state.loras.includes('DMD')")

    # unrated: no stars anywhere (the option text is exactly the name and the
    # tooltip is just the description)
    page.click("#lora-add")
    combo_pick(page, page.locator(".lora-row .lora-name"), "DMD")
    inp = page.locator(".lora-row .lora-name .combo-input")
    assert inp.input_value() == "DMD"
    assert inp.get_attribute("title") == "forge desc"
    assert combo_items(page, page.locator(".lora-row .lora-name")) == ["DMD"]

    # the Edit LoRA dialog starts unrated and offers the four labels
    page.click("#lora-manage")
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'LoRA configuration'"
    )
    page.locator(
        "#dialog-body .preset-manage-row:has-text('DMD') button").first.click()
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'Edit LoRA'"
    )
    rating = page.locator("#dialog-body .lora-rating")
    assert rating.evaluate("el => el.value") == "0"
    assert page.eval_on_selector_all(
        "#dialog-body .lora-rating option", "els => els.map(e => e.textContent)"
    ) == ["-", f"Negative ({STAR})", f"Neutral ({STAR * 2})", f"Positive ({STAR * 3})"]

    rating.select_option("3")
    # the select's own label takes the rating colour (a native select cannot
    # colour just its stars)
    assert "rating-3" in rating.get_attribute("class")
    assert rating.evaluate("el => getComputedStyle(el).color") == LIME
    page.click("#dialog-ok")
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'LoRA configuration'",
        timeout=5000,
    )
    assert json.loads(jpath.read_text())["rating"] == 3

    # the manage list row shows the stars
    assert manage_rows(page) == [f"DMD ({STAR * 3})"]
    page.click("#dialog-ok")  # close the manage dialog
    page.wait_for_function("document.getElementById('dialog').hidden === true")

    # the closed field stays plain text; the rating rides on its tooltip
    inp = page.locator(".lora-row .lora-name .combo-input")
    assert inp.input_value() == "DMD"
    assert inp.get_attribute("title") == f"forge desc ({STAR * 3})"
    # the open list shows the stars and colours only that span, not the name
    combo_open(page, page.locator(".lora-row .lora-name"))
    item = page.locator(".lora-row .lora-name .combo-item[data-value='DMD']")
    cls, star_color, item_color = _star_state(item)
    assert cls == "combo-stars rating-3"
    assert star_color == LIME
    assert star_color != item_color
    assert item.text_content() == f"DMD ({STAR * 3})"
    page.keyboard.press("Escape")


def test_unrated_lora_keeps_its_plain_text(page, server):
    base, root = server
    _seed_lora(root, "PLAIN")
    _open(page, base, "state.loras.includes('PLAIN')")
    page.click("#lora-add")
    combo_pick(page, page.locator(".lora-row .lora-name"), "PLAIN")
    assert page.locator(".lora-row .lora-name .combo-item[data-value='PLAIN']"
                        ).evaluate("el => el.querySelector('.combo-stars') === null")


# ---------------- checkpoints ----------------


def test_checkpoint_rating_stars_in_the_model_dropdown(page, server):
    base, _ = server
    _open(page, base)

    # unrated: the entry text is exactly what it always was
    assert combo_items(page, page.locator("#model")) == ["Mock Model (default)"]
    assert page.locator("#model .combo-input").input_value() == "Mock Model (default)"

    _rate_checkpoint(page, 1)
    # saving the dialog materialized the default entry into a file
    # configuration, so the "(default)" suffix is gone; the field text stays
    # plain and the stars only appear in the list and the tooltip
    assert page.locator("#model .combo-input").input_value() == "Mock Model"
    assert page.locator("#model .combo-input").get_attribute("title") == f"({STAR})"
    combo_open(page, page.locator("#model"))
    item = page.locator("#model .combo-item[data-value='mock-model']")
    cls, star_color, item_color = _star_state(item)
    assert cls == "combo-stars rating-1"
    assert star_color == RED
    assert star_color != item_color
    page.keyboard.press("Escape")

    # a second configuration of the same checkpoint shares the rating
    page.click("#cfg-create")
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'New model configuration'"
    )
    page.locator("#dialog-body .cfg-name").fill("Mock variant")
    page.click("#dialog-ok")
    # create jumps straight into the new configuration's edit dialog
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'Model configuration'"
    )
    assert page.locator("#dialog-body .cfg-rating").evaluate("el => el.value") == "1"
    page.click("#dialog-cancel")
    page.wait_for_function("state.entries.length === 2")
    assert combo_items(page, page.locator("#model")) == [
        f"Mock Model ({STAR})", f"Mock variant ({STAR})"
    ]


def test_checkpoint_rating_shows_up_in_the_preset_dialog(page, server):
    base, _ = server
    _open(page, base)
    _rate_checkpoint(page, 2)
    page.evaluate("openPresetDialog(null)")
    page.wait_for_function(
        "document.getElementById('dialog-title').textContent === 'New preset'"
    )
    # a native <option> cannot colour a substring: plain stars only
    texts = page.eval_on_selector_all(
        ".preset-row:has(#preset-cb-model_config_name) select option",
        "els => els.map(e => e.textContent)")
    assert texts == [f"Mock Model ({STAR * 2})"]
