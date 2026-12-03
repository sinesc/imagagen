# Plan: "Save UI parameters" button next to the negative prompt

## Goal

A small button to the right of the negative-prompt textarea that writes the
generation parameters **as currently configured in the UI** (not the
metadata of the selected thumbnail) as a `.json` file into the output
directory. The file format must be byte-compatible with the existing
SHIFT+click-save sidecar (`/api/save` with `save_json: true`):
`json.dumps(metadata.parse_parameters(params_text), indent=2, ensure_ascii=False) + "\n"`.

The negative-prompt textarea gives up the horizontal space (it shrinks; the
button sits in a flex row next to it).

## Key design decision: build the JSON server-side

The client does NOT assemble the JSON. A new endpoint reuses the exact same
pipeline a generation uses (`resolve_settings` -> `metadata.build_parameters`
-> `metadata.parse_parameters` -> `json.dumps(indent=2)`), so the format can
never drift from the sidecar format.

## Server changes (`src/imagagen/app.py`)

### 1. Extract shared request preparation from `/api/generate`

`/api/generate` currently resolves everything inline (config entry lookup,
`resolve_settings`, `filter_loras_for_family`, style + LoRA-text application,
`applied_tags`, `meta_styles`, `sag_section`, wildcard validation). Extract
the part from "cfg_id resolution" through "applied_tags" into a helper
`_prepare_generation(body: GenerateBody)` returning a small context
(a dataclass or dict) with:

- `entry` (resolved ConfigEntry), `info` (registry ModelInfo), `family`
- `sampler`, `scheduler`, `cfg`, `rsteps` (from `resolve_settings`; cfg/steps
  may be `None` = backend built-in), `sag_section`
- `loras` (family-filtered), `disabled_loras` (incl. foreign-family additions)
- `meta_styles`, `applied_tags`

`/api/generate` calls the helper and then continues unchanged (plan,
`queue.submit`, ...). Keep the same 400 error responses (no model available,
ConfigError, wildcard errors) by raising/returning JSONResponse as today.

### 2. Shared sidecar writer

Extract the file-writing tail of the `/api/save` `save_json` branch into

```python
def _write_params_json(params_text: str, prompt: str) -> Path:
    meta = metadata.parse_parameters(params_text)   # normalizes legacy too
    out = next_output_path(config.output_dir, prompt, ext=".json")
    out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    return out
```

`/api/save` (save_json branch) and the new endpoint both use it -> identical
output format by construction.

### 3. New endpoint `POST /api/save-params`

Body: `GenerateBody` (same model as `/api/generate`, so the client sends the
identical payload). Flow:

1. `ctx = _prepare_generation(body)`; propagate its 400s.
2. Build the parameters text with `metadata.build_parameters(...)` using the
   same rules `_result_to_png` (queue.py) applies, minus the job:
   - `prompt` / `negative_prompt`: the RAW `body.prompt` / `body.negative_prompt`
     (same as `meta_prompt`/`meta_negative`; wildcards stay unresolved -
     the per-seed picks do not exist yet)
   - `steps` / `cfg`: `ctx.rsteps` / `ctx.cfg` when resolved by the model
     configuration, else the backend built-in from `resolve_defaults`
     (see 4. and "Concrete values")
   - `sampler` / `scheduler`: `ctx.sampler` / `ctx.scheduler` when set, else
     the backend class default (see 4.)
   - `seed`: `body.seed`, with `-1` resolved to a fresh
     `random.randrange(2**31)` (exactly `GenerateRequest.resolved_seed()`)
   - `width` / `height`: `body.width` / `body.height` verbatim
   - `model_name`: `info.name` (fallback `entry.model_id`, like queue.py:529);
     `model_hash`: see 4.; `model_family`: `family`; `model_config`: `entry.name`
   - `denoise`: `body.denoise` if `body.mode != "generate"` else `None`
     (matches the queue rule)
   - `rotation`: `body.rotation or None`
   - `loras` / `disabled_loras`: `ctx.loras` / `ctx.disabled_loras`
   - `styles`: `ctx.meta_styles`
   - `soft_inpainting`: same construction as `/api/generate` (only for the
     inpaint modes, values from `sag_section`)
   - `sag`: `SelfAttentionGuidance(enabled=ctx.sag_enabled, ...)` always
     (matches generate: the sag_* keys ride unconditionally)
   - `distilled`: the EFFECTIVE mode (`entry.distilled and
     supports_distilled`, matching queue.py's "Distilled" rule) if
     `family == "flux"` else `None`; `turbo`: `entry.turbo` if
     `family == "krea2"` else `None`
   - `reference_caption` / `reference_sections`: `None` (the caption only
     exists after running the VLM; keys are omitted, like a generate job
     without a reference image)
   - `activation_tags`: `ctx.applied_tags or None`
   - `placement`: `body.placement` only for `mode == "inpaint_not_masked"`
     and non-centered (matches the queue rule), else `None`
3. `out = _write_params_json(params_text, body.prompt)`;
   return `{"ok": True, "path": out.name}`.

### 4. Backend defaults + model hash without loading the model

The metadata needs concrete `sampler`/`scheduler`/`steps`/`cfg`/`model_hash`
even when the backend is not resident:

- Add `def backend_class_for_family(family: str) -> type[ModelBackend]` in
  `src/imagagen/models.py` (mirrors the existing if/elif in the factory
  around line 414, but returns the class without instantiating). Use
  `cls.default_sampler` / `cls.default_scheduler` (existing class attributes)
  when `resolve_settings` returned `None`.
- Add a classmethod `resolve_defaults(distilled: bool, turbo: bool,
  supports_distilled: bool) -> tuple[int, float]` on `ModelBackend`
  returning the built-in `(steps, cfg)` for the "model default" sentinel:
  - base/SDXL: `(20, 7.0)` (the current literals in
    `backends/__init__.py:400` / `sdxl.py:1061`)
  - Z-Image: `(8, 1.0)` (`zimage/__init__.py:89,92`)
  - Flux: `steps = 4 if not supports_distilled else 20`;
    `cfg = 3.5 (guidance) if (distilled and supports_distilled) else 1.0`
    (`flux.py:703-707,754-756`)
  - Krea 2: `turbo -> (8, 1.0)`, raw -> `(12, 1.5)`
    (`krea2/__init__.py:1029-1033`)

  Refactor each backend's `sample()` sentinel resolution to call the same
  classmethod (replacing the inline literals) so the endpoint and the
  backend can never drift - single source of truth.
- Flux schnell-class detection (`supports_distilled`) is a checkpoint-file
  fact, not a load-time surprise: add
  `flux_checkpoint_supports_distilled(path) -> bool` in `backends/flux.py`
  that lists tensor names WITHOUT loading data - `safetensors.safe_open(...)
  .keys()` for safetensors, `gguf.GGUFReader(path, fields="T")` tensor names
  for GGUF (both already used in `gguf_ops.py`) - and checks for
  `guidance_in.in_layer.weight` (the same key `FluxBackend.__init__` uses,
  flux.py:185). The endpoint calls it only for the flux family; the backend
  `__init__` keeps its existing in-memory check.
- `model_hash`: the backends compute it from the checkpoint file
  (`sdxl._model_hash` / `flux._model_hash`, identical md5-of-first-100MB
  implementations). Move one copy to a shared helper (e.g.
  `imagagen/models.py::model_hash(path)` or a small util module), have both
  backends import it, and call it with `info.path` in the new endpoint.
  (If the backend happens to be loaded we could reuse its cached hash, but
  recomputing is simpler and only reads <= 100 MB.)

### Concrete values (resolved without loading the backend)

The JSON always carries concrete values, never the `-1`/null sentinels:

- `seed`: `-1` resolves to a fresh random seed (same call as
  `GenerateRequest.resolved_seed()`).
- `steps`/`cfg`: user value -> model-config override (`resolve_settings`)
  -> `resolve_defaults(...)` built-in (see 4.). For Flux the recorded `cfg`
  is the guidance value in distilled mode, the classic CFG value otherwise
  (exactly what the generation PNG records), and the schnell demotion is
  picked up from the checkpoint probe.
- `sampler`/`scheduler`: backend class defaults when unset.
- `distilled`/`turbo`: the effective flags (schnell demotion applied).
- The ONE exception: `width`/`height` = `-1` (auto size, inpaint modes
  only) is written verbatim - resolving it needs the canvas mask bounding
  box (the InpaintPlan), which is a per-canvas snapshot concern, not a UI
  setting. The normal case (concrete sizes) is always concrete.

## Frontend changes

### `src/imagagen/static/index.html`

Wrap the negative textarea in a flex row with the button:

```html
<div class="negative-row">
  <textarea id="negative" placeholder="Negative prompt"></textarea>
  <button id="btn-save-params" class="mini"
    title="save the current UI settings as a .json parameters file (same format as Shift+click on Save)">JSON</button>
</div>
```

(Button label: see open question 2.)

### `src/imagagen/static/style.css`

```css
/* the negative prompt shares its row with the save-params button */
#prompts .negative-row { display: flex; gap: 0.45rem; align-items: stretch; }
#prompts .negative-row #negative { flex: 1; min-width: 0; }
#btn-save-params { width: 2.2rem; flex: none; }
```

(`#negative { height: 30px; }` stays; the button stretches to the row.)
The existing PNG/JSON drop wiring on `#negative` keeps working (the drop
target is still the textarea itself).

### `src/imagagen/static/app.js`

- Extract the body construction from `generate()` into
  `buildGenerateBody()` (returns the current object literal); `generate()`
  calls it, so the save-params payload can never drift from a real generate.
- Wire the click:

```js
$("btn-save-params").onclick = async () => {
  try {
    const r = await api("/api/save-params", buildGenerateBody());
    setStatus(`Saved ${r.path}`);
  } catch (err) {
    setStatus(`Save failed: ${err.message}`, true);
  }
};
```

No hotkey, no ui-state entry (the button is stateless).

## Tests

- `tests/integration/test_api.py`:
  - `POST /api/save-params` with a minimal body (existing mock-model fixture
    setup) -> `{"ok": true, "path": "1-....json"}`, file exists in
    `output_dir`, parses as JSON, carries `format`/`version`/`prompt`/
    `model_config`/`model_family`/`model_hash` and the UI values.
  - Concrete resolution: send `seed: -1`, `steps: -1`, `cfg: -1` -> the
    written `seed` is a concrete int (not -1), `steps`/`cfg` equal the
    backend's `resolve_defaults` built-ins.
  - Parity: generate with the mock backend, save the sidecar via
    `/api/save save_json`, then `/api/save-params` with the same body ->
    the two JSON docs are equal except for `seed` (random per call):
    `assert saved_a | {"seed": -1} == saved_b | {"seed": -1}` style
    comparison (or pop `seed` from both).
  - Error: unknown `model_id` -> 400 (same error text as generate).
- Unit test for `resolve_defaults` per family (base/Z-Image/Flux
  schnell+distilled variants/Krea 2 turbo+raw) - cheap, no GPU.
- `tests/ui/test_save_ui_params_ui.py` (pattern:
  `tests/ui/test_json_save_import_ui.py`): open page, set prompt/seed, click
  `#btn-save-params`, wait for status `Saved 1-....json`, assert the file
  exists and `json.loads(...)["prompt"]` matches; assert the button is
  visible and the negative textarea still accepts a metadata drop.

## Verification

- `uv run pytest tests/integration/test_api.py -k "save_params or save_json"`
  (the existing save_json tests now go through the shared writer).
- `uv run pytest tests/ -k "resolve_defaults or backend"` (quick CPU-only
  subset) to catch the `sample()` sentinel-resolution refactor regressions.
- `uv run pytest tests/ui/test_save_ui_params_ui.py` (Playwright, mock
  server; run only this file).
- `uv run ruff check src` (per repo lint conventions).
- Manual GPU spot check (optional): real SDXL config, set steps/cfg to model
  default, click the button, drop the .json onto the prompt -> all controls
  restore.

## Commit

Single commit: button + endpoint + shared helpers + tests (plan committed
with the implementation).

## Decisions (settled with the user)

- Concrete values everywhere, including a fresh random seed when the UI
  seed is -1 (see "Concrete values").
- Button label: `JSON`.
- Filename: current UI prompt via `next_output_path` (e.g.
  `3-my prompt.json`), same scheme as every other save.
