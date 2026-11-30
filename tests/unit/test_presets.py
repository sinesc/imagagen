"""Setting presets: file layout, CRUD, controls filtering."""

import json

import pytest

from imagagen.presets import PRESET_FIELDS, Preset, PresetStore


def test_save_list_get_delete(tmp_path):
    s = PresetStore(tmp_path / "presets")
    assert s.names() == []
    p = Preset(name="Big square", width=1024, height=1024,
               controls={"width": True, "height": True, "steps": False})
    id_ = s.save(p)
    assert id_ == "big-square"
    assert (tmp_path / "presets" / "big-square.json").is_file()
    assert s.names() == ["Big square"]
    got = s.get("big-square")
    assert got.name == "Big square"
    assert s.delete("Big square")
    assert s.names() == []
    assert not s.delete("Big square")


def test_file_layout(tmp_path):
    s = PresetStore(tmp_path / "presets")
    s.save(Preset(name="Big square", width=1024, height=1024, steps=30,
                  loras=[("sdxl/dmd2", 0.8)],
                  controls={"width": True, "height": True, "steps": True,
                            "loras": True}))
    on_disk = json.loads((tmp_path / "presets" / "big-square.json").read_text())
    assert on_disk["name"] == "Big square"
    assert on_disk["width"] == 1024
    assert on_disk["steps"] == 30
    assert on_disk["loras"] == [["sdxl/dmd2", 0.8]]
    assert on_disk["cfg"] is None  # unset settings stay null
    assert on_disk["controls"]["width"] is True
    assert on_disk["controls"]["seed"] is False  # normalized to full field list


def test_sampler_scheduler_empty_string_roundtrip(tmp_path):
    """sampler/scheduler "" means "use model default" (the main UI's empty
    option) and must survive the round trip, unlike null (unset)."""
    s = PresetStore(tmp_path / "presets")
    s.save(Preset(name="Reset", sampler="", scheduler="", mode=None,
                  controls={"sampler": True, "scheduler": True}))
    got = s.get("reset")
    assert got.sampler == ""
    assert got.scheduler == ""
    assert got.controlled() == {"sampler": "", "scheduler": ""}
    with pytest.raises(ValueError):
        Preset(name="x", mode="")  # mode has no empty state


def test_get_by_display_name_or_id(tmp_path):
    s = PresetStore(tmp_path / "presets")
    s.save(Preset(name="Set defaults", steps=-1, cfg=-1.0))
    assert s.get("set-defaults") is not None   # sanitized id
    assert s.get("Set defaults") is not None   # display name
    assert s.get("set-defaults") == s.get("Set defaults")
    assert s.get("missing") is None


def test_controlled_returns_only_checked_settings(tmp_path):
    s = PresetStore(tmp_path / "presets")
    p = Preset(name="Size only", width=512, height=768, steps=99,
               controls={"width": True, "height": True})
    s.save(p)
    got = s.get("size-only")
    assert got.controlled() == {"width": 512, "height": 768}


def test_group_field(tmp_path):
    s = PresetStore(tmp_path / "presets")
    s.save(Preset(name="A", group="Touchup"))
    s.save(Preset(name="B"))  # ungrouped
    # the list API payload: names keep file order, group null when unset
    assert [(p.name, p.group) for p in s.all()] == [("A", "Touchup"), ("B", None)]
    got = s.get("a")
    assert got.group == "Touchup"
    on_disk = json.loads((tmp_path / "presets" / "a.json").read_text())
    assert on_disk["group"] == "Touchup"
    # "" is normalized to None (the UI sends null, be lenient)
    assert Preset(name="x", group="").group is None
    assert Preset(name="x", group=None).group is None
    with pytest.raises(ValueError):
        Preset(name="x", group="y" * 121)


def test_model_config_name_field(tmp_path):
    """A preset may control the model configuration (stored by NAME, like the
    PNG metadata's "model_config"); presets saved before the field existed
    default to unset + unchecked."""
    s = PresetStore(tmp_path / "presets")
    p = Preset(name="With config", model_config_name="Mock tuned",
               controls={"model_config_name": True})
    s.save(p)
    on_disk = json.loads((tmp_path / "presets" / "with-config.json").read_text())
    assert on_disk["model_config_name"] == "Mock tuned"
    assert on_disk["controls"]["model_config_name"] is True
    assert s.get("with-config").controlled() == {"model_config_name": "Mock tuned"}
    assert "model_config_name" in PRESET_FIELDS

    # an old preset file without the key: unset and NOT controlled
    (tmp_path / "presets" / "old.json").write_text(
        json.dumps({"name": "Old", "width": 64, "controls": {"width": True}}))
    old = s.get("old")
    assert old.model_config_name is None
    # controls are normalized to the full field list only when written out
    # (to_dict = what the API sends), so an old file reads as unchecked
    assert old.to_dict()["controls"]["model_config_name"] is False
    assert old.controlled() == {"width": 64}


def test_validation(tmp_path):
    s = PresetStore(tmp_path / "presets")
    # pydantic ValidationError is a ValueError subclass
    with pytest.raises(ValueError):
        s.save(Preset(name="", width=1024))
    with pytest.raises(ValueError):
        s.save(Preset(name="x", width=9999))
    with pytest.raises(ValueError):
        s.save(Preset(name="x", mode="bogus"))


def test_model_default_sentinels_allowed(tmp_path):
    """steps/cfg of -1 mean "use model default" (same as the form), so a
    preset must be able to carry them."""
    s = PresetStore(tmp_path / "presets")
    p = Preset(name="Set defaults", steps=-1, cfg=-1.0,
               controls={"steps": True, "cfg": True})
    s.save(p)
    got = s.get("set-defaults")
    assert got.controlled() == {"steps": -1, "cfg": -1.0}
    with pytest.raises(ValueError):
        Preset(name="x", steps=-2)
    with pytest.raises(ValueError):
        Preset(name="x", cfg=-1.5)


def test_soft_inpaint_not_a_preset_field(tmp_path):
    """Soft inpainting and SAG are not preset fields: their enable flags
    and options live in the model configuration."""
    s = PresetStore(tmp_path / "presets")
    p = Preset(name="Inpaint", mode="inpaint_masked",
               controls={"mode": True})
    s.save(p)
    on_disk = json.loads((tmp_path / "presets" / "inpaint.json").read_text())
    assert "soft_inpaint" not in on_disk
    got = s.get("inpaint")
    assert got.controlled() == {"mode": "inpaint_masked"}
    assert "soft_inpaint" not in PRESET_FIELDS and "sag" not in PRESET_FIELDS


def test_save_with_old_name_renames(tmp_path):
    """Saving with old_name (editing a preset) renames it: the old file is
    deleted, nothing is duplicated."""
    s = PresetStore(tmp_path / "presets")
    s.save(Preset(name="SDXL 1024x1280 Standard", width=1024, height=1280))
    assert (tmp_path / "presets" / "sdxl-1024x1280-standard.json").is_file()
    s.save(Preset(name="1024x1280 Portrait", width=1024, height=1280),
           old_name="SDXL 1024x1280 Standard")
    assert s.names() == ["1024x1280 Portrait"]
    assert not (tmp_path / "presets" / "sdxl-1024x1280-standard.json").exists()
    assert s.get("1024x1280 Portrait").width == 1024


def test_save_same_name_no_old_name(tmp_path):
    """Saving without old_name (new preset) or with the unchanged name (edit
    without renaming) still overwrites in place, no stray files."""
    s = PresetStore(tmp_path / "presets")
    s.save(Preset(name="A", width=64))
    s.save(Preset(name="B", width=64))
    assert s.names() == ["A", "B"]
    s.save(Preset(name="A", width=128), old_name="A")  # unchanged name
    assert s.names() == ["A", "B"]
    assert s.get("a").width == 128


def test_rotation_roundtrip(tmp_path):
    s = PresetStore(tmp_path / "presets")
    p = Preset(name="Rot", rotation=90, controls={"rotation": True})
    s.save(p)
    on_disk = json.loads((tmp_path / "presets" / "rot.json").read_text())
    assert on_disk["rotation"] == 90
    assert on_disk["controls"]["rotation"] is True
    assert s.get("rot").controlled() == {"rotation": 90}
    # a preset file with rotation 45 validates; 30 does not
    (tmp_path / "presets" / "rot45.json").write_text(
        json.dumps({"name": "Rot45", "rotation": 45}))
    assert s.get("rot45").rotation == 45
    with pytest.raises(ValueError):
        Preset(name="x", rotation=30)
    assert "rotation" in PRESET_FIELDS


def test_unknown_keys_ignored_on_save(tmp_path):
    s = PresetStore(tmp_path / "presets")
    p = Preset.model_validate({"name": "p", "width": 64,
                               "controls": {"width": True, "bogus": True}})
    s.save(p)
    on_disk = json.loads((tmp_path / "presets" / "p.json").read_text())
    assert "bogus" not in on_disk["controls"]
    assert set(PRESET_FIELDS) >= set(on_disk["controls"])
