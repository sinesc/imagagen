# Plan: Shift+click save as .json + drop .json to import parameters

Two small features:

1. Holding SHIFT while clicking the save button saves a `.json` text file
   containing the image's generation parameters instead of the `.png` image
   (hotkeys: CTRL+S saves the PNG as before, CTRL+SHIFT+S the parameters).
2. Dropping a `.json` file onto the prompt or negative-prompt field imports
   its parameters into the UI, exactly like dropping a PNG with metadata
   (without touching the canvas).

## Current state (relevant code)

- `src/imagagen/static/app.js`
  - `$("btn-save").onclick` (~line 3150): `forceSync()` then
    `api("/api/save", { prompt })`, status `Saved ${r.path}`.
    The Ctrl+S hotkey (~line 3269) calls `$("btn-save").onclick()` with no
    event argument.
  - `wirePromptDrop()` (~line 2846): drop handler on `#prompt`/`#negative`,
    currently filters for PNG files only and calls `importPng(file)`.
  - `importPng(file)` (~line 2607): POSTs the file bytes to `/api/png-meta`,
    uploads the PNG to the canvas, then `applyPngMeta(meta, width, height)`.
  - `applyPngMeta(meta, width, height)`: applies prompt/negative/steps/cfg/
    seed/width/height/denoise/rotation/sampler/scheduler/loras/styles/model
    config to the controls. Fully reusable as-is for JSON import.
- `src/imagagen/app.py`
  - `SaveBody` (line 285): only `prompt: str`.
  - `/api/save` (~line 1482): `canvas.to_png_bytes()` written to
    `next_output_path(config.output_dir, _origin_prompt(body.prompt))`.
  - `_origin_prompt()` reads the current entity's `parameters` chunk via
    `canvas.entity_info(canvas.current_id())` and `metadata.parse_parameters`
    (JSON + legacy A1111 text both supported).
  - `/api/png-meta` (~line 1151): opens the payload as an image for
    width/height, `metadata.read_metadata(data)` for the meta dict, then a
    shared normalization block (LoRA name resolution, style extraction for
    foreign metadata, `config_id` resolution, `model_missing` flagging).
- `src/imagagen/paths.py::next_output_path(output_dir, prompt)` hardcodes the
  `.png` extension.
- `src/imagagen/metadata.py::parse_parameters(text)` accepts both our JSON
  format and legacy A1111 text and normalizes to one dict shape.

## Backend changes

### 1. `paths.py` - extension parameter

`next_output_path(output_dir, prompt, ext=".png")`; build the filename with
`ext` instead of the hardcoded `.png`. Default keeps all callers unchanged.

### 2. `app.py` - `/api/save` JSON mode

- `SaveBody`: add `save_json: bool = False`.
- In `/api/save`, when `save_json` is true:
  - Get the current entity's info: `info = canvas.entity_info(canvas.current_id())`.
  - Extract the raw `parameters` chunk text (same lookup `_origin_prompt`
    does). If absent/empty, return
    `JSONResponse({"error": "no generation metadata for this image"}, 400)`
    (uploads/foreign images without metadata).
  - Normalize: `meta = metadata.parse_parameters(text)` (handles both our
    JSON chunks and legacy A1111 text from imported PNGs), then write
    `json.dumps(meta, indent=2, ensure_ascii=False)` + trailing newline to
    `next_output_path(config.output_dir, _origin_prompt(body.prompt), ext=".json")`.
  - Return the same `{"ok": True, "path": out.name}` shape.
- The PNG path stays exactly as before when `save_json` is false.

### 3. `app.py` - `/api/png-meta` accepts JSON payloads

At the top of the handler, sniff the body: if the stripped payload starts
with `{` (or is not a PNG at all - keep it simple: try the sniff first),
treat it as a parameters file:

- `meta = metadata.parse_parameters(data.decode("utf-8", "replace"))`;
  on parse failure return `{"error": "could not read parameters"}` 400.
- `width, height = meta.get("width"), meta.get("height")` (may be None;
  the client only uses them when meta is None, which cannot happen here).
- Skip the `Image.open` / `metadata.read_metadata` branch.
- Everything below (normalization block: LoRA resolution, styles,
  `config_id`, `model_missing`) runs unchanged - our JSON carries a `styles`
  key so the A1111 `extract_styles` branch is correctly skipped.

This reuses the whole existing normalization pipeline, so a dropped `.json`
gets the same model-config matching / LoRA resolution as a dropped PNG.

## Frontend changes (`static/app.js`)

### 1. Save button

```js
$("btn-save").onclick = async (e) => {
  const asJson = Boolean(e && e.shiftKey);
  try {
    await forceSync();
    const r = await api("/api/save", { prompt: $("prompt").value, save_json: asJson });
    setStatus(`Saved ${r.path}`);
  } catch (err) { setStatus(`Save failed: ${err.message}`, true); }
};
```

The Ctrl+S hotkey calls `onclick()` with no event, so it keeps saving the
PNG; a new CTRL+SHIFT+S branch calls `onclick({ shiftKey: true })` (with
`preventDefault()`, Chrome otherwise opens its "Save all as" dialog).

### 2. JSON drop on prompt fields

- New `importJson(file)` next to `importPng`:

```js
async function importJson(file) {
  try {
    const text = await file.text();
    const res = await fetch("/api/png-meta", { method: "POST", body: text });
    if (!res.ok) throw new Error((await res.json().catch(() => null))?.error || `png-meta: ${res.status}`);
    const { meta, width, height } = await res.json();
    const note = await applyPngMeta(meta, width, height); // no canvas upload
    viewRefresh();
    if (note) setStatus(note, true);
    else setStatus(`Imported parameters from ${file.name}`);
  } catch (e) {
    setStatus(`Parameters import failed: ${e.message}`, true);
  }
}
```

- In `wirePromptDrop()`, accept both file kinds:

```js
const png = files.find((f) => f.type === "image/png" || /\.png$/i.test(f.name));
if (png) { importPng(png); return; }
const json = files.find((f) => f.type === "application/json" || /\.json$/i.test(f.name));
if (json) { importJson(json); return; }
setStatus("Drop a PNG or JSON file");
```

- Canvas drop and thumbnail-strip drop stay PNG-only (unchanged).
- Update the `importPng`/`wirePromptDrop` comments to mention JSON.

## Tests

- `tests/integration/test_api.py` (or a new `test_save_json_api.py`):
  - generate with MockBackend, `POST /api/save {"prompt": ..., "save_json": true}`
    -> a `<n>-<prompt>.json` file exists in the output dir, `json.loads` works,
    contains the prompt/seed/model keys.
  - entity without metadata (plain upload) -> 400 with an error message.
  - `POST /api/png-meta` with a JSON parameters payload -> normalized meta
    returned (config_id resolved for a known model, width/height echoed).
  - `POST /api/png-meta` with invalid JSON -> 400.
- `tests/ui/` Playwright test (mock server):
  - generate, `page.click("#btn-save", modifiers=[Shift])` -> status line
    matches `Saved .*\.json`; plain click still saves `.png`;
    CTRL+S saves `.png`, CTRL+SHIFT+S saves `.json`.
  - drop a JSON file onto `#prompt` (DataTransfer with a JSON File) ->
    prompt/steps/seed values updated, status `Imported parameters from ...`.

## Verification

- Run the new integration tests + the touched UI tests only (Playwright is
  slow).
- Manual: generate, Shift+click save, check the `.json` output file; drop it
  back onto the prompt field, check controls restore.
