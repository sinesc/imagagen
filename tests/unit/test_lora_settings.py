"""Tests for apply_lora_texts (LoRA activation/negative text in the prompt)
and the optional-activation-text tag split the UI toggles work on."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from imagagen import models as model_module
from imagagen.config import Config
from imagagen.lora_settings import (
    LoraSettings,
    activation_tag_universe,
    all_settings,
    apply_lora_texts,
    get_settings,
    save_settings,
    split_tags,
)


def make_config(tmp_path: Path) -> Config:
    config = Config(root=tmp_path)
    loras = config.loras_dir / "sdxl"
    loras.mkdir(parents=True)
    return config


def add_lora(config: Config, name: str, **fields) -> None:
    f = config.loras_dir / "sdxl" / f"{name}.safetensors"
    f.write_bytes(b"")
    if fields:
        f.with_suffix(".json").write_text(
            json.dumps(fields, indent=4) + "\n", encoding="utf-8"
        )


def test_append_without_placeholder(tmp_path):
    config = make_config(tmp_path)
    add_lora(
        config, "a",
        **{"activation text": "blue eyes", "negative text": "blurry"},
    )
    prompt, negative = apply_lora_texts(
        "a cat", "ugly", [("a", 1.0)], config
    )
    assert prompt == "a cat, blue eyes"
    assert negative == "ugly, blurry"


def test_placeholder_wraps_prompt(tmp_path):
    config = make_config(tmp_path)
    add_lora(
        config, "b",
        **{"activation text": "photo of {prompt}, 8k",
           "negative text": "{prompt} is not blurry"},
    )
    prompt, negative = apply_lora_texts(
        "a cat", "blurry", [("b", 0.5)], config
    )
    assert prompt == "photo of a cat, 8k"
    assert negative == "blurry is not blurry"


def test_empty_texts_are_noop(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "c")  # no settings file at all
    add_lora(config, "d", **{"activation text": "", "negative text": ""})
    prompt, negative = apply_lora_texts(
        "a cat", "ugly", [("c", 1.0), ("d", 0.8)], config
    )
    assert prompt == "a cat"
    assert negative == "ugly"


def test_unknown_names_are_skipped(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "e", **{"activation text": "sparkles"})
    prompt, negative = apply_lora_texts(
        "a cat", "", [("missing", 1.0), ("e", 0.3)], config
    )
    assert prompt == "a cat, sparkles"
    assert negative == ""


def test_multiple_loras_in_list_order(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "f", **{"activation text": "red hair"})
    add_lora(config, "g", **{"activation text": "green eyes"})
    prompt, _ = apply_lora_texts(
        "a cat", "", [("f", 1.0), ("g", 0.5), ("f", 0.5)], config
    )
    assert prompt == "a cat, red hair, green eyes, red hair"


def test_placeholder_chains_across_loras(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "h", **{"activation text": "[{prompt}]"})
    add_lora(config, "i", **{"activation text": "({prompt})"})
    prompt, _ = apply_lora_texts("a cat", "", [("h", 1.0), ("i", 1.0)], config)
    assert prompt == "([a cat])"


def test_split_tags():
    assert split_tags("blue eyes, 8k ,, photo of {prompt}") == [
        "blue eyes", "8k", "photo of {prompt}"
    ]
    assert split_tags("") == []


def test_activation_text_never_shows_up_as_a_tag(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "j", **{"activation text": "red hair, green eyes"})
    # the Forge field has no tags: the UI toggle row (and the request's tag
    # universe) comes from the optional activation text only
    assert activation_tag_universe([("j", 1.0)], config) == []


def test_activation_tag_universe(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "j",
             **{"optional activation text": "red hair, green eyes"})
    add_lora(config, "k",
             **{"optional activation text": " green eyes , 8k"})
    add_lora(config, "l")  # no settings file -> no tags
    # LoRA list order, deduped across LoRAs (a repeated tag has one toggle)
    assert activation_tag_universe(
        [("j", 1.0), ("k", 0.5), ("l", 1.0), ("missing", 1.0)], config
    ) == ["red hair", "green eyes", "8k"]


def test_optional_text_is_appended_after_the_activation_text(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "m",
             **{"activation text": "photo of {prompt}",
                "optional activation text": "8k, sharp focus",
                "negative text": "blurry, low res"})
    prompt, negative = apply_lora_texts("a cat", "", [("m", 1.0)], config)
    assert prompt == "photo of a cat, 8k, sharp focus"
    assert negative == "blurry, low res"


def test_disabled_tags_drop_only_those_tags(tmp_path):
    config = make_config(tmp_path)
    add_lora(
        config, "m",
        **{"activation text": "signature style",
           "optional activation text": "red hair, green eyes, 8k",
           "negative text": "blurry, low res"},
    )
    prompt, negative = apply_lora_texts(
        "a cat", "", [("m", 1.0)], config, ["green eyes"]
    )
    # the plain activation text is unaffected by the tag selection
    assert prompt == "a cat, signature style, red hair, 8k"
    # the negative text is NOT split into tags: it applies as a whole
    assert negative == "blurry, low res"


def test_disabled_tags_are_per_lora_and_keep_the_order(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "n", **{"optional activation text": "one, two"})
    add_lora(config, "o", **{"optional activation text": "three, four"})
    prompt, _ = apply_lora_texts(
        "a cat", "", [("n", 1.0), ("o", 1.0)], config, ["two", "three"]
    )
    assert prompt == "a cat, one, four"


def test_all_tags_disabled_applies_no_optional_text(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "p",
             **{"activation text": "always here",
                "optional activation text": "x, y",
                "negative text": "bad"})
    prompt, negative = apply_lora_texts(
        "a cat", "", [("p", 1.0)], config, ["x", "y"]
    )
    assert prompt == "a cat, always here"
    assert negative == "bad"  # the negative text is not affected


def test_disabled_tags_unknown_ones_are_inert(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "q", **{"optional activation text": "only tag"})
    prompt, _ = apply_lora_texts(
        "a cat", "", [("q", 1.0)], config, ["a tag of a removed lora"]
    )
    assert prompt == "a cat, only tag"


# ---------------- one LoRA tree scan per call ----------------
# Resolving every LoRA through get_settings/settings_path rescanned the
# whole loras/ tree per LoRA (quadratic: seconds with ~400 LoRAs on disk,
# which delayed the UI when a preset switched the model configuration).

@pytest.fixture
def walk_counter(monkeypatch):
    """Counts imagagen.models._discover_loras calls (one LoRA tree scan)."""
    calls: list[str | None] = []
    real = model_module._discover_loras

    def counting(*args, **kwargs):
        calls.append(args[1] if len(args) > 1 else kwargs.get("family"))
        return real(*args, **kwargs)

    monkeypatch.setattr(model_module, "_discover_loras", counting)
    return calls


def test_all_settings_scans_once_and_matches_get_settings(tmp_path, walk_counter):
    config = make_config(tmp_path)
    for i in range(20):
        add_lora(config, f"l{i}", **{"description": f"d{i}"})
    add_lora(config, "nosettings")  # no .json -> absent
    expected = get_settings("l7", config)
    walk_counter.clear()
    settings = all_settings(config)
    assert len(settings) == 20
    assert settings["l7"] == expected
    assert "nosettings" not in settings
    assert len(walk_counter) == 1, f"scanned {len(walk_counter)} times"


def test_apply_lora_texts_scans_once(tmp_path, walk_counter):
    config = make_config(tmp_path)
    for i in range(20):
        add_lora(config, f"l{i}", **{"activation text": f"a{i}"})
    walk_counter.clear()
    prompt, _ = apply_lora_texts(
        "cat", "", [(f"l{i}", 1.0) for i in range(20)], config
    )
    assert prompt == "cat, " + ", ".join(f"a{i}" for i in range(20))
    assert len(walk_counter) == 1, f"scanned {len(walk_counter)} times"


def test_activation_tag_universe_scans_once(tmp_path, walk_counter):
    config = make_config(tmp_path)
    for i in range(20):
        add_lora(config, f"l{i}", **{"optional activation text": f"t{i}"})
    walk_counter.clear()
    tags = activation_tag_universe(
        [(f"l{i}", 1.0) for i in range(20)] * 2, config
    )
    assert tags == [f"t{i}" for i in range(20)]
    assert len(walk_counter) == 1, f"scanned {len(walk_counter)} times"


# ---------------- rating (0-3 stars, imagagen-only settings key) ----------------


def test_rating_round_trips_through_the_settings_file(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "r")
    saved = save_settings("r", LoraSettings(rating=3), config)
    assert saved["rating"] == 3
    assert get_settings("r", config)["rating"] == 3
    # a re-save of the other fields keeps the stored rating (the file is
    # updated, not rewritten from scratch)
    save_settings("r", LoraSettings(description="d", rating=3), config)
    assert get_settings("r", config)["description"] == "d"
    assert get_settings("r", config)["rating"] == 3


def test_missing_rating_reads_as_unrated(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "r", **{"description": "forge file"})
    assert get_settings("r", config)["rating"] == 0
    # and all_settings (the /api/loras payload) exposes it the same way
    assert all_settings(config)["r"]["rating"] == 0


def test_rating_out_of_range_is_rejected(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "r")
    with pytest.raises(ValidationError):
        LoraSettings(rating=4)
    with pytest.raises(ValidationError):
        LoraSettings(rating=-1)


def test_rating_save_preserves_unknown_forge_keys(tmp_path):
    config = make_config(tmp_path)
    add_lora(config, "r", **{"sd version": "SDXL"})
    save_settings("r", LoraSettings(rating=2), config)
    data = json.loads((config.loras_dir / "sdxl" / "r.json").read_text("utf-8"))
    assert data["sd version"] == "SDXL"
    assert data["rating"] == 2
