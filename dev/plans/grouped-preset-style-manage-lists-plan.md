# Grouped manage lists + group-scoped preset names

## Goal

1. "Style configuration" and "Setting presets" management dialogs list their
   entries grouped under a header per group (sorted by group name, then by
   item name) instead of the flat `name — group` rows.
2. Presets are identified by (group, name): two presets in different groups
   may share a name. Preset files of grouped presets get the group in their
   filename; existing (ungrouped) preset files keep working and are renamed
   on their next save.

## Decisions

- Group order in the manage lists: **ungrouped items first** (no header),
  then groups alphabetically (`localeCompare`), items alphabetically inside
  each group - the same convention the style/preset dropdowns already use.
- Preset identity = `(group, name)`. The API keeps addressing presets by
  *display name* plus an optional `group`; no new id concept is exposed.
  A **present but empty** group means "the ungrouped preset", an **absent**
  group means "search every group" (an ambiguous name then finds nothing).
- Grouped preset filename: `<sanitize(group)>__<sanitize(name)>.json`
  (two underscores as the separator; `sanitize_prompt` output only contains
  `[a-z0-9-]`, so `__` can never appear inside a sanitized part and the
  scheme is unambiguous). Ungrouped presets keep `<sanitize(name)>.json`.
- Legacy files are never rewritten eagerly: a preset whose stored `group` is
  set but whose filename has no group prefix keeps loading (lookup is by
  scanning, not by filename), and the next save writes the new filename and
  removes the old one.
- Styles keep being identified by name alone (`styles.csv`, generation,
  ui-state, PNG metadata all key on the name). Only the *display* changes.

## Backend - `src/imagagen/presets.py`

Filename helper (module level, used by all store methods):

```python
def preset_stem(group: str | None, name: str) -> str:
    """Filename stem for a preset: grouped presets are prefixed with the
    group so the same name can be used in several groups."""
    n = sanitize_prompt(name, max_len=120)
    return f"{_group_key(group)}__{n}" if group else n


def _group_key(group: str | None) -> str:
    """Comparison key of a group ("" = ungrouped; sanitize_prompt's "image"
    fallback for empty strings must not leak into it)."""
    return sanitize_prompt(group, max_len=120) if group else ""
```

`PresetStore` changes:

- `_path(self, group, name)` -> `self.dir / f"{preset_stem(group, name)}.json"`.
- `_scan(self) -> list[tuple[Path, Preset]]`: loads every file of
  `sorted(self.dir.glob("*.json"))` with `_load(f)` (a new staticmethod doing
  the `Preset.model_validate` + error swallowing `get()` used to do) and
  keeps the file next to the preset - a legacy file's name need not match
  what `preset_stem()` would produce for it. `all()` returns just the
  presets.
- `_entries(self, name, group) -> list[tuple[Path, Preset]]`: the scan
  filtered by name (display name OR its sanitized form, matching today's
  `get("set-defaults") == get("Set defaults")`) and by `_group_key(group)`.
  `group=None` searches every group, `""` the ungrouped ones.
- `get(self, name, group=None)`: `matches = self._entries(name, group)`;
  return `matches[0][1]` when there is exactly one, else `None` (an
  ambiguous name reports "unknown preset").
- `save(self, preset, old_name=None, old_group=None)`: writes to
  `_path(preset.group, preset.name)`, then - when `old_name` is given -
  unlinks every file of `_entries(old_name, old_group)` except the one just
  written. Resolving the old file by scanning (not by building its expected
  name) is what makes a rename, a group change AND the legacy-filename
  migration all work. Returns `path.stem`.
- `delete(self, name, group=None) -> bool`: unlink `self._entries(name,
  group)[0][0]`; return False when there is no match or more than one.

`PresetSaveRequest`: add `old_group: str | None = Field(default=None, max_length=120)`.

## Backend - `src/imagagen/app.py`

```python
@app.get("/api/presets/{name}")
def preset_get(name: str, group: str | None = None) -> dict:
    # FastAPI gives None for an absent ?group and "" for ?group= (ungrouped)
    p = app.state.preset_store.get(name, group=group)
    ...

@app.post("/api/presets")
def preset_save(req: PresetSaveRequest) -> dict:
    p = Preset.model_validate(req.model_dump(exclude={"old_name", "old_group"}))
    id_ = app.state.preset_store.save(p, old_name=req.old_name,
                                      old_group=req.old_group)

@app.post("/api/presets/delete")
def preset_delete(body: dict) -> dict:
    name = body.get("name", "")
    group = body.get("group") if "group" in body else None
```

`/api/presets` (list) is unchanged (`{name, group}` per preset).

## Frontend - `src/imagagen/static/app.js`

### Shared grouped list renderer

Both manage dialogs build the same shape of DOM. Add a helper next to the
other dialog helpers:

```js
// Row order for the management lists (styles, presets): ungrouped items
// first (no header), then one header per group (alphabetical), items sorted
// by name inside a group - the convention the dropdowns already use.
function groupManageRows(items) {
  const byName = (a, b) => a.name.localeCompare(b.name);
  const out = [];
  items.filter((p) => !p.group).sort(byName).forEach((p) => out.push({ item: p }));
  const groups = [...new Set(items.map((p) => p.group).filter(Boolean))]
    .sort((a, b) => a.localeCompare(b));
  for (const g of groups) {
    out.push({ header: g });
    items.filter((p) => p.group === g).sort(byName)
      .forEach((p) => out.push({ item: p }));
  }
  return out;
}
```

Render loop in both dialogs: `for (const row of groupManageRows(shown))`;
for a header entry append `el("div", { class: "preset-manage-group" },
row.header)` and `continue`, for an item entry (`row.item`) the existing
`.preset-manage-row`. `render()` also clears `.preset-manage-group` now.

### `openStyleManage`

- Row label becomes just `s.name` (plus the existing `" (temporary)"`
  suffix); the ` — group` suffix is dropped since the header carries it.
- Filter: keep matching name **or** group
  (`(s.name + " " + (s.optgroup || "")).toLowerCase().includes(filter)`),
  so typing a group name keeps the whole group's rows (and thus its header).

### `openPresetManage`

- Same header rendering; `.preset-manage-name` text is the bare name (it
  already is).
- Filter: `!filter || (p.name + " " + (p.group || "")).toLowerCase().includes(filter)`
  (name-only today; extend so group filtering keeps a group's rows).
- `openEditor` fetches with the group:
  `` `/api/presets/${encodeURIComponent(name)}?group=${encodeURIComponent(p.group || "")}` ``
- delete sends `{ name, group: p.group || "" }` ("" = ungrouped; an absent
  group would search every group).
- confirm message: `Delete preset "${name}"?` unchanged (group is visible
  from the header).

### `openPresetDialog` save

```js
if (existing && !isClone) { body.old_name = existing.name; body.old_group = existing.group || null; }
```

### `uniquePresetName(base)`

Uniqueness is now per group: pass the group in and compare only against
presets of that group:

```js
function uniquePresetName(base, group) {
  const g = (group || "").toLowerCase();
  const names = new Set(state.presets
    .filter((p) => (p.group || "").toLowerCase() === g)
    .map((p) => p.name.toLowerCase()));
  ...
}
```

Call site: `uniquePresetName(`${p.name} copy`, p.group)`.

### Preset dropdown / apply

`fillPresetSelect` option values become composite so duplicate names stay
selectable: `value = p.group ? `${p.group}/${p.name}` : p.name` (text stays
the bare name, groups are already rendered as headers). Add

```js
// unique combobox value for a preset (names may repeat across groups)
const presetKey = (p) => (p.group ? `${p.group}/${p.name}` : p.name);
```

- `applyPreset(key)`: resolve the entry with
  `const entry = state.presets.find((p) => presetKey(p) === key)` (build the
  key the same way on both sides, so a group/name containing "/" cannot be
  mis-split; only a deliberate `A`+`B/C` vs `A/B`+`C` pair could collide),
  then fetch `/api/presets/<name>?group=<group>` with `entry.name` /
  `entry.group`, keep `$("preset").value = key` (the combobox maps value ->
  text for display), set `state.activePreset = { name, keys: [...] }`, and
  keep the status texts on the bare name (`Preset "X" applied`).
  (The field loop inside renamed its variable to `field`: it no longer
  shadows the `key` parameter.)
- `loadPresets` restore check: `if (state.presets.some((p) => presetKey(p) === cur)) sel.value = cur;`

## CSS - `src/imagagen/static/style.css`

Next to `.preset-manage-row` (same look as a combobox section header, so the
lists and the dropdowns read alike):

```css
.preset-manage-group {
  font-size: 0.68rem; color: #888; text-transform: uppercase; letter-spacing: 0.03em;
  padding-top: 0.4rem; margin-top: 0.1rem;
  border-top: 1px solid #333;
}
.preset-manage-group:first-child { border-top: 0; padding-top: 0; margin-top: 0; }
```

## Tests

`tests/unit/test_presets.py`

- Update `test_group_field`: a grouped preset's file is
  `touchup__a.json`; `s.get("A", group="Touchup")` and `s.get("a")`
  (name-only fallback) both resolve it.
- New `test_duplicate_names_across_groups`: save `("Beach", "Locations")`
  and `("Beach", "Visual Style")` and `("Beach", None)`; three files
  (`locations__beach.json`, `visual-style__beach.json`, `beach.json`),
  `all()` returns three, `get("Beach", group="Locations")` returns the right
  one, `get("Beach")` (ambiguous) returns None, `delete("Beach", group=...)`
  removes exactly one.
- New `test_group_change_renames_file` (old_name + old_group) and
  `test_legacy_ungrouped_file_migrates_on_save`: write
  `{"name": "Legacy", "group": "G"}` into `legacy.json`, assert it loads
  (with and without a group), then
  `save(preset, old_name="Legacy", old_group="G")` - the group the UI sends -
  produces `g__legacy.json`, removes `legacy.json` and leaves exactly one
  preset behind. Dropping the group moves it back to `legacy.json`.

`tests/integration/test_config_api.py::test_preset_crud_and_apply_payload`

- Add a grouped preset and assert `GET /api/presets/Grouped?group=Touchup`
  and the name-only fallback; add a duplicate-name-in-two-groups case with a
  delete by (name, group).

`tests/ui/conftest.py`

- New helpers `manage_list(page)` (the open management dialog's list as
  `[kind, text]` pairs, kind `'group'`/`'item'`) and `manage_rows(page)
  (item texts only, for row indexing)`.

`tests/ui/test_styles_ui.py::test_style_manage_create_edit_delete`

- The list is now headers + bare names (`["item", "Plain"], ["group",
  "Background"], ["item", "Dunes"], ...`); row-index lookups use
  `manage_rows(page).index(...)`.

`tests/ui/test_config_ui.py`

- `test_preset_groups_in_dropdown_and_dialog`: assert the manage list shows
  the "Outpaint 1440p" header above `New grouped` / `Outpaint A` /
  `Outpaint B` and `Loose` above it, ungrouped; assert the new grouped
  preset's file is `outpaint-1440p__new-grouped.json`.
- New `test_preset_duplicate_names_across_groups`: create `Beach` in
  "Locations", `Beach` in "Visual Style" and an ungrouped `Beach` via the
  API; assert three rows under their headers, edit the "Locations" one
  (width) and assert only that preset changed and that the bare name is now
  ambiguous (404), delete the "Visual Style" one and assert the other two
  survive; finally pick `Locations/Beach` from the main dropdown and assert
  it applies (and the closed box shows the bare "Beach").
- New `test_preset_legacy_group_file_migrates_on_edit`: write a
  group-carrying `legacy.json` into the presets dir, edit it in the UI and
  assert the file became `grp__legacy.json` (no duplicate left, still one
  preset in the list).
- `test_preset_clone_prefills_new_preset`: the source is in "Grp" while
  "Src copy" is ungrouped, so the clone keeps the plain "Src copy" (names
  are unique per group) and the two end up in `grp__src-copy.json` and
  `src-copy.json`.
- Existing tests that assert `document.getElementById('preset').value`
  ("Small", "Use tuned", "Set defaults") keep passing: those presets are
  ungrouped, so key == name.

## Verification

1. `uv run pytest tests/unit/test_presets.py tests/integration/test_config_api.py -q`
2. Targeted UI tests:
   `uv run pytest tests/ui/test_styles_ui.py::test_style_manage_create_edit_delete tests/ui/test_config_ui.py -k preset -q`
3. Manual sanity with the real `user/presets` files: they all load unchanged
   (their files are ungrouped even where a group is stored - legacy layout,
   migrated on the next save).

## Notes

- Styles are *not* name-scoped by group: two styles with the same name in
  different groups still collide in `styles.csv` (upsert by name) and stay
  ambiguous for generation. Only their display changed (decided).
- The preset dropdown option value is `group/name` for grouped presets
  (display text unchanged). Any test/UI code reading `#preset.value` for a
  *grouped* preset must use the composite key.
- A preset moved out of a group on save leaves no trace of the old
  `<group>__<name>.json` file (it is found by scanning), same as renames.
