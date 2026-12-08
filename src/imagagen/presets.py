"""Setting presets (user/presets/*.json).

A preset captures some of the image-generation settings. Each setting has a
checkbox ("controls") deciding whether the preset controls that setting: on
select, only the checked settings are written into the form, everything else
is left untouched (concept.md).

File layout (one JSON per preset, filename = sanitized name, prefixed with
the sanitized group for grouped presets so the same name can exist in
several groups: ``touchup__big-square.json`` vs ``big-square.json``):

    {"name": "Big square",
     "group": null,  # optional group label for the dropdown's optgroups
     "model_config_name": null,  # model configuration NAME to select (see below)
     "width": 1024, "height": 1024,
     "steps": null, "cfg": null, "seed": null, "batch": null,
     "sampler": null, "scheduler": null, "mode": null, "denoise": null,
     "mask_padding": null, "loras": null,
     "controls": {"width": true, "height": true}}

``model_config_name`` stores the model configuration's NAME (the same
convention as the PNG metadata's ``model_config`` key, see metadata.py), not
its selector id: renaming a configuration breaks the preset either way, and
the name is what the user reads. Preset files written before the field
existed simply lack the key -> None + controls["model_config_name"] = false.
(The field is not called ``model_config``: pydantic reserves that name for a
model's own configuration dict.)
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from .paths import sanitize_prompt

#: the settings a preset may control, in UI order
PRESET_FIELDS = (
    # first: applying it re-reads the sampler/scheduler lists and the LoRA
    # family, so it has to happen before the other fields are written
    "model_config_name",
    "width",
    "height",
    "rotation",
    "steps",
    "cfg",
    "seed",
    "batch",
    "sampler",
    "scheduler",
    "mode",
    "denoise",
    "mask_padding",
    "oversample",
    "placement_x",
    "placement_y",
    "loras",
)


class PresetError(Exception):
    """User-facing preset error."""


class Preset(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    # optional group label (the main UI's preset dropdown renders one
    # optgroup per group; empty-group presets are plain options)
    group: str | None = Field(default=None, max_length=120)
    # the model configuration to select (its NAME, as the model selector
    # lists it); None = leave the model dropdown untouched. Applying it also
    # switches the family, so the sampler/scheduler lists and the LoRA list
    # follow (see applyPreset in app.js). Not named ``model_config``: that is
    # pydantic's reserved model-configuration attribute.
    model_config_name: str | None = Field(default=None, max_length=120)
    # -1 = the auto-size sentinel (mask bounding box, inpaint modes only)
    width: int | None = Field(default=None, ge=-1, le=4096)
    height: int | None = Field(default=None, ge=-1, le=4096)
    # source rotation (degrees, positive = clockwise; None = leave as-is)
    rotation: int | None = Field(default=None, ge=-180, le=180)
    # steps/cfg: -1 = the "use model default" sentinel (same as the form)
    steps: int | None = Field(default=None, ge=-1, le=150)
    cfg: float | None = Field(default=None, ge=-1.0)
    seed: int | None = None
    batch: int | None = Field(default=None, ge=1, le=32)
    sampler: str | None = None
    scheduler: str | None = None
    mode: str | None = Field(default=None, pattern="^(generate|inpaint_masked|inpaint_not_masked)$")
    denoise: float | None = Field(default=None, ge=0.0, le=1.0)
    mask_padding: int | None = Field(default=None, ge=0, le=2048)
    oversample: float | None = Field(default=None, ge=0.1, le=4.0)
    # normalized outpaint source placement ("inpaint not masked" only):
    # 0 = flush left/top, 1 = flush right/bottom, 0.5 = centered
    placement_x: float | None = Field(default=None, ge=0.0, le=1.0)
    placement_y: float | None = Field(default=None, ge=0.0, le=1.0)
    loras: list[tuple[str, float]] | None = None
    controls: dict[str, bool] = Field(default_factory=dict)

    @field_validator("group", mode="before")
    @classmethod
    def _group_empty_to_none(cls, v):
        """The UI sends null for an empty group; be lenient about ""."""
        if v is not None and str(v).strip() == "":
            return None
        return v

    @field_validator("rotation")
    @classmethod
    def _rotation_multiple_of_45(cls, v: int | None) -> int | None:
        if v is not None and v % 45:
            raise ValueError("rotation must be a multiple of 45")
        return v

    def to_dict(self) -> dict:
        d = self.model_dump()
        # full field list, unchecked = false (unknown keys dropped)
        d["controls"] = {k: bool(d["controls"].get(k, False)) for k in PRESET_FIELDS}
        return d

    def controlled(self) -> dict:
        """Only the settings this preset controls (for UI application)."""
        out = {}
        d = self.model_dump()
        for k in PRESET_FIELDS:
            if d["controls"].get(k):
                out[k] = d[k]
        return out


class PresetSaveRequest(Preset):
    """POST /api/presets body. ``old_name``/``old_group`` name the preset
    being edited; when either changes, the old file is deleted (a rename
    instead of creating a new preset)."""

    old_name: str | None = Field(default=None, max_length=120)
    old_group: str | None = Field(default=None, max_length=120)


def preset_stem(group: str | None, name: str) -> str:
    """Filename stem of a preset: grouped presets are prefixed with the
    group, so the same name can be used in several groups.

    ``sanitize_prompt`` only ever emits [a-z0-9-], so the "__" separator can
    never appear inside a sanitized part and the scheme is unambiguous."""
    n = sanitize_prompt(name, max_len=120)
    return f"{_group_key(group)}__{n}" if group else n


def _group_key(group: str | None) -> str:
    """Comparison key of a group ("" = ungrouped; sanitize_prompt's "image"
    fallback for empty strings must not leak into it)."""
    return sanitize_prompt(group, max_len=120) if group else ""


class PresetStore:
    """Loads/saves user/presets/*.json. Thread-safe (saves are rare)."""

    def __init__(self, presets_dir: Path) -> None:
        self.dir = presets_dir
        self._lock = threading.RLock()

    def _path(self, group: str | None, name: str) -> Path:
        return self.dir / f"{preset_stem(group, name)}.json"

    def _scan(self) -> list[tuple[Path, Preset]]:
        """(file, preset) of every loadable preset file, in case-insensitive
        filename order.

        The file is kept alongside the preset: a legacy file's name need not
        match what preset_stem() would produce for it."""
        out: list[tuple[Path, Preset]] = []
        if self.dir.is_dir():
            for f in sorted(self.dir.glob("*.json"), key=lambda p: p.name.lower()):
                p = self._load(f)
                if p is not None:
                    out.append((f, p))
        return out

    def all(self) -> list[Preset]:
        """Every loadable preset, in case-insensitive filename order."""
        with self._lock:
            return [p for _, p in self._scan()]

    def names(self) -> list[str]:
        return [p.name for p in self.all()]

    @staticmethod
    def _load(f: Path) -> Preset | None:
        try:
            return Preset.model_validate(json.loads(f.read_text("utf-8")))
        except (OSError, json.JSONDecodeError, Exception):
            return None

    def _entries(self, name: str, group: str | None) -> list[tuple[Path, Preset]]:
        """The (file, preset) pairs whose display name matches (a preset is
        addressed by its display name or by its sanitized form, so both
        resolve to the same entry; the group is compared the same way).

        ``group=None`` searches every group; "" means the ungrouped ones.
        """
        want = sanitize_prompt(name, max_len=120)
        want_group = None if group is None else _group_key(group)
        out = []
        for f, p in self._scan():
            if want_group is not None and _group_key(p.group) != want_group:
                continue
            if p.name == name or sanitize_prompt(p.name, max_len=120) == want:
                out.append((f, p))
        return out

    def get(self, name: str, group: str | None = None) -> Preset | None:
        """Look up a preset by display name (or sanitized form) and group
        ("" = ungrouped, None = any group). Without a group a name that
        matches several presets is ambiguous and returns None (the caller
        reports "unknown preset").

        The lookup scans the loaded files rather than building a filename,
        so a legacy preset whose file predates the group prefix (or whose
        group was edited by hand) still resolves."""
        with self._lock:
            matches = self._entries(name, group)
            return matches[0][1] if len(matches) == 1 else None

    def save(self, preset: Preset, old_name: str | None = None,
             old_group: str | None = None) -> str:
        """Save the preset (in place if its name and group are unchanged).
        If ``old_name`` is given, every other file holding that preset is
        deleted: renaming or re-grouping renames the preset instead of
        creating a new one, and a legacy file (written before grouped
        presets got the group prefix) is replaced by the new filename."""
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            path = self._path(preset.group, preset.name)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(preset.to_dict(), indent=2, ensure_ascii=False) + "\n",
                           "utf-8")
            tmp.replace(path)
            if old_name:
                # found by scanning (its filename may predate the group
                # prefix), never by building the expected filename
                for f, _ in self._entries(old_name, old_group):
                    if f != path:
                        f.unlink(missing_ok=True)
            return path.stem

    def delete(self, name: str, group: str | None = None) -> bool:
        """Delete the preset with this name and group ("" = ungrouped).
        Without a group an ambiguous name deletes nothing."""
        with self._lock:
            matches = self._entries(name, group)
            if len(matches) != 1:
                return False
            matches[0][0].unlink(missing_ok=True)
            return True
