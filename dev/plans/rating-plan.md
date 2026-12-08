# LoRA / checkpoint rating plan

0-3 star rating (0 = unrated) for checkpoints and LoRAs, edited in the
"Model configuration" and "Edit LoRA" dialogs and shown as stars in the main
UI's model and LoRA dropdowns.

Rating labels: `-` (unrated), `Negative (★)`, `Neutral (★★)`, `Positive (★★★)`.

## Design decisions

- **Checkpoint rating is keyed by the checkpoint (model id), not by the model
  configuration.** Every configuration of one checkpoint (file configs and the
  in-memory default entry) shows the same stars, and the rating survives
  renaming or deleting a configuration. It is written by the config-dialog
  save (`POST /api/model-configs`), so rating a checkpoint that only has an
  in-memory default entry materializes it into a file configuration - exactly
  as every other edit in that dialog already does.
- **Storage.** Checkpoint ratings go into one small file
  `user/checkpoint-ratings.json` (`{"<model id>": 2}`), LoRA ratings into the
  existing settings `.json` next to each `.safetensors` (imagagen-only key
  `"rating"`, same precedent as `"optional activation text"`; unknown keys in
  Forge files are preserved, and Forge ignores ours).
- **Not generation settings.** Ratings are user preferences: they are not
  written to PNG metadata, not exported/imported with the JSON parameter
  sidecars, and not part of ui-state.
- **Star coloring.** The combobox option list is DOM (`<li>`), so only the star
  substring gets a colored `<span>`. The closed field is an `<input>` and
  cannot color a substring: it shows the stars in the field's normal colour
  (`SomeGreatModel (★★★)`), the open list shows them coloured. The preset
  dialog's "Model configuration" `<select>` shows **plain, uncoloured** stars
  (native `<option>` text cannot be partially coloured).

## Backend

### `src/imagagen/config.py`

New property next to `model_configs_dir`:

```python
@property
def checkpoint_ratings_path(self) -> Path:
    """Checkpoint ratings (model id -> 0..3), one small JSON."""
    return self.user_dir / "checkpoint-ratings.json"
```

### New `src/imagagen/ratings.py`

```python
"""Checkpoint ratings: user/checkpoint-ratings.json, model id -> 0..3.

0 (unrated) is not stored: entries with rating 0 are removed, so the file
only lists checkpoints the user actually rated. Keyed by the model id (the
path under models/<family>/, no extension), so all model configurations of
one checkpoint share its rating and the in-memory default entry of an
unconfigured checkpoint can be rated without materializing a config file.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path


class CheckpointRatings:
    """Loads/saves user/checkpoint-ratings.json. Thread-safe (saves are rare)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()

    def _load(self) -> dict[str, int]:
        try:
            data = json.loads(self.path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        return {k: v for k, v in data.items()
                if isinstance(v, int) and 0 < v <= 3}

    def all(self) -> dict[str, int]:
        with self._lock:
            return self._load()

    def get(self, model_id: str) -> int:
        return self._load().get(model_id, 0)

    def set(self, model_id: str, rating: int) -> None:
        """Store the rating; 0 (unrated) removes the entry."""
        with self._lock:
            data = self._load()
            if rating:
                data[model_id] = rating
            else:
                data.pop(model_id, None)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                           "utf-8")
            tmp.replace(self.path)
```

### `src/imagagen/app.py`

- Wiring in `create_app` (next to `app.state.preset_store`):
  `app.state.ratings = CheckpointRatings(config.checkpoint_ratings_path)`
  (import alongside `PresetStore`). Also add `get_settings` to the existing
  `from .lora_settings import (...)` list (used below).
- `LoraSettingsBody` gains `rating: int | None = Field(default=None, ge=0, le=3)`:
  `None` (the default, so every existing caller and test body keeps working)
  means "leave the rating already stored in the settings file untouched".
  `LoraSettingsBody` is a plain body model, so the handler fills it in from the
  file before validating:

  ```python
  data = body.model_dump(exclude={"name"})
  if data["rating"] is None:
      # a settings save that does not mention the rating keeps the stored one
      data["rating"] = (get_settings(body.name, config) or {}).get("rating", 0)
  s = LoraSettings.model_validate(data)
  ```
- `/api/models` (`list_models`): attach the rating exactly like `family` is
  attached today, so `ConfigEntry`/`ConfigStore` stay rating-agnostic:

  ```python
  ratings = app.state.ratings.all()
  for e in entries:
      d = e.to_dict()
      d["family"] = family_of.get(e.model_id, "sdxl")
      d["rating"] = ratings.get(e.model_id, 0)
  ```

- `ModelConfigUpsert` gains `rating: int | None = Field(default=None, ge=0, le=3)`
  (in `model_configs.py`, on the *upsert* body only - not on `ModelConfig`, so
  the rating never lands in `user/model-configs/*.json`). `None` = "leave the
  checkpoint's rating untouched": many existing callers (tests, dev scripts)
  post config bodies without a rating and must not silently clear one.
- `upsert_model_config`: validate the config without the rating, then store it
  for the checkpoint:

  ```python
  mc = ModelConfig.model_validate(body.model_dump(exclude={"id", "rating"}))
  entry = app.state.config_store.save(mc, id_=body.id)
  if body.rating is not None:
      app.state.ratings.set(mc.model, body.rating)
  ```

  `create_model_config` needs nothing: a variant of a checkpoint inherits that
  checkpoint's rating automatically.

### `src/imagagen/lora_settings.py`

- `LoraSettings` gains `rating: int = Field(default=0, ge=0, le=3)` with a
  comment that it is imagagen-only.
- `_FILE_KEYS` gains `"rating": "rating"` (so `_from_file`/`_to_file` and
  therefore `/api/loras`' `settings` payload carry it automatically).

## Frontend

### `src/imagagen/static/ui-elements.js` (combobox)

Options gain an optional `stars: number` (0/absent = no stars). `text` stays
star-free, so filtering, sorting and `pathGroupOptions` grouping are
untouched (it already spreads `{...o}`, so `stars` survives the split).

```js
const STAR = "\u2605";
const starSuffix = (o) => (o && o.stars ? " (" + STAR.repeat(o.stars) + ")" : "");
// a filter typed into a field that already displays " (★★)" must not match
// against the star suffix
const stripStars = (s) => s.replace(/\s*\(\u2605+\)\s*$/, "");
```

Inside `makeCombobox`:

- `textFor(v)`: `return o ? o.text + starSuffix(o) : v;`
- `render()`: filter on `stripStars(filter).trim().toLowerCase()`; build the
  item so only the stars are coloured:

  ```js
  const li = el("li", { class: "combo-item", role: "option", title: o.title });
  if (o.stars) {
    li.append(el("span", {}, o.text),
              el("span", { class: `combo-stars rating-${o.stars}` }, starSuffix(o)));
  } else {
    li.textContent = o.text;
  }
  ```

- new method next to `root.setOptions`:

  ```js
  // re-read the display text (and re-render an open list) from the current
  // options: callers use it when an option's stars changed behind the widget
  root.refresh = () => {
    input.value = value ? textFor(value) : "";
    input.title = value ? titleFor(value) : "";
    if (list.classList.contains("open")) open(input.value);
  };
  ```

### `src/imagagen/static/style.css`

```css
/* 0-3 star ratings: red / orange / lime. A combobox item colours only its
   .combo-stars span; a dialog's rating <select> colours its whole label (a
   native select cannot colour a substring) - the #dialog-body prefix is
   needed because the dialog's generic input/select rule (further down in the
   file) sets the text colour with higher specificity. */
.rating-1 { color: #e06c5a; }  /* negative */
.rating-2 { color: #e8a33d; }  /* neutral */
.rating-3 { color: #7ec95a; }  /* positive */
#dialog-body select.rating-1 { color: #e06c5a; }
#dialog-body select.rating-2 { color: #e8a33d; }
#dialog-body select.rating-3 { color: #7ec95a; }
.combo-stars { opacity: 0.95; }
```

### `src/imagagen/static/app.js`

Shared widget (put it near `opt()`):

```js
// 0-3 star ratings, edited in the config/LoRA dialogs and shown as stars in
// the model and LoRA dropdowns. The dialog <select> colours its whole label
// (a native select cannot colour a substring); the combobox list colours only
// the star span (see makeCombobox's `stars` option field).
const RATING_OPTIONS = [
  [0, "-"], [1, "Negative (\u2605)"], [2, "Neutral (\u2605\u2605)"],
  [3, "Positive (\u2605\u2605\u2605)"],
];
const starText = (n) => (n > 0 ? " (" + "\u2605".repeat(n) + ")" : "");
function ratingSelect(cls, value) {
  const r = Math.max(0, Math.min(3, value | 0));
  const s = el("select", { class: `${cls} rating-${r}` });
  RATING_OPTIONS.forEach(([v, t]) => s.append(opt(String(v), t)));
  s.value = String(r);
  s.onchange = () => { s.className = `${cls} rating-${s.value | 0}`; };
  return s;
}
const ratingOf = (s) => parseInt(s.value, 10) || 0;
```

Wiring:

1. **`modelOptions(models)`** - add `stars: x.rating || 0` to each option.
   Rated default entries read `Mock Model (default) (★★★)` (stars last, so the
   existing `(default)` suffix and its tests are untouched).
2. **`refreshModels()`** - after `sel.setOptions(...)` and the value restore,
   call `sel.refresh()` so the closed field picks up a rating saved from the
   config dialog.
3. **`loraRow()`** - add `stars: state.loraSettings[n]?.rating || 0` to the
   option objects (the option list is a function, so it re-reads the current
   settings every time the list opens). This also puts stars on the LoRA rows
   inside the config dialog and the preset dialog for free.
4. **`openConfigDialog()`** - a `Rating` row after the `Model` row, in `box`:

   ```js
   const ratingIn = ratingSelect("cfg-rating", prefill ? prefill.rating : entry.rating);
   ```

   `entry.rating` comes from `/api/models` (`state.entries`); include
   `rating: ratingOf(ratingIn)` in `snapCfg()` and in the
   `POST /api/model-configs` body (the dialog always sends a concrete value,
   including 0 for "unrated", so un-rating a checkpoint works).
5. **`openLoraDialog()`** - a `Rating` row after `Preferred weight`:

   ```js
   const ratingIn = ratingSelect("lora-rating", s.rating);
   ```

   Add `rating: ratingOf(ratingIn)` to the `POST /api/loras/settings` body, and
   after the save refresh the LoRA dropdowns that display this name:

   ```js
   document.querySelectorAll(".lora-name").forEach((c) => {
     if (c.value === name) c.refresh();
   });
   ```

6. **`openLoraManage()`** - append the stars to each row's name (coloured span,
   same classes as the combobox items):

   ```js
   const nameEl = el("span", { class: "preset-manage-name" }, n);
   const r = state.loraSettings[n]?.rating || 0;
   if (r) nameEl.append(el("span", { class: `combo-stars rating-${r}` }, starText(r)));
   ```

7. **`openPresetDialog()`** - the "Model configuration" options carry plain,
   uncoloured stars (a native `<option>` cannot colour a substring); the
   option VALUE stays the configuration name, so `applyPreset` is untouched:

   ```js
   state.entries.forEach((e) => input.append(opt(
     e.name,
     (e.is_default ? `${e.name} (default)` : e.name) + starText(e.rating))));
   ```

Out of scope (deliberately): stars in the preset manage list and the style
lists (nothing to rate there).

## Tests

- `tests/unit/test_ratings.py` - `CheckpointRatings`: unset -> 0, set/get +
  persist, `set(id, 0)` removes the entry and the file stays valid, a corrupt
  file reads as empty, junk/out-of-range values dropped on load.
- `tests/unit/test_lora_settings.py` - rating round-trips through the settings
  `.json` (`save_settings` -> `get_settings`), a file without the key reads 0,
  out-of-range rejected, Forge keys (`"sd version"`) still preserved.
- `tests/integration/test_rating_api.py` - `/api/models` entries carry
  `rating` (0 by default); `POST /api/model-configs` with `rating` writes
  `user/checkpoint-ratings.json`, every configuration of that checkpoint
  reports it, the rating is NOT written into the config file, a config save
  without a `rating` key leaves it untouched, `rating: 0` clears it, 4 and -1
  -> 422. LoRA side: `/api/loras` reports `rating`, saving it writes the file
  (Forge keys preserved), a settings save without `rating` keeps the stored
  one.
- `tests/ui/test_rating_ui.py` (mock server, conftest helpers):
  - LoRA: seed `loras/sdxl/DMD.safetensors`, rate it 3 in the Edit LoRA dialog;
    the settings `.json` contains `"rating": 3`, the manage row reads
    `DMD (★★★)`, the sidebar LoRA dropdown's closed input reads
    `DMD (★★★)`, and its open item has `.combo-stars.rating-3` in the lime
    colour while the name part keeps the item's own colour.
  - Checkpoint: rate the mock entry 1 in the config dialog; `#model
    .combo-input` reads `Mock Model (★)` (the save materialized the default
    entry, so the `(default)` suffix is gone), the open item's star span is
    `rating-1` in red; a created variant of the same checkpoint shows the same
    stars and its dialog prefills the rating.
  - Preset dialog: its "Model configuration" options read
    `Mock Model (★★)` (plain text, no colour).
  - Unrated entries keep their old text (no `(★)` suffix, no `.combo-stars`
    element), so the existing `combo_items(...) == ["Mock Model (default)"]`
    assertions still hold.
- Updated expectations: `tests/integration/test_api.py::test_models_endpoint`
  (entries now carry `"rating": 0`) and
  `tests/integration/test_config_api.py::test_lora_settings` (the settings
  dict/file now carry `"rating": 0`).

## Verification order

1. `pytest tests/unit/test_ratings.py tests/unit/test_lora_settings.py tests/unit/test_model_configs.py`
2. `pytest tests/integration/test_config_api.py tests/integration/test_api.py`
3. `pytest tests/ui/test_rating_ui.py tests/ui/test_config_ui.py tests/ui/test_lora_settings_ui.py`
4. Full suite before committing.
