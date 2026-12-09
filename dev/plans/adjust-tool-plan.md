# Adjust tool plan

Add a toolbar button (hotkey `a`) that opens a dialog with sliders for
brightness, contrast, saturation and colour temperature. The dialog shows a
live preview of the effect on the canvas image; confirming creates a new
`adjust:{n}` entity/thumbnail (the pre-adjust image stays restorable), exactly
like Upscale/Resize. Dialog settings persist in `ui-state.json`.

## Design decisions

- **Dialog button, not a canvas tool** (like Upscale/Resize): the result is a
  new entity, the source stays pinned as a restorable thumbnail.
- **Whole image, mask untouched.** Adjusting is a colour operation, not a
  masked one; the mask is copied verbatim to the new entity.
- **No GPU, no job.** Pure numpy/PIL, synchronous request handler, no gpu_lock
  (same as `/api/resize`).
- **Live preview is client-side.** The pixel math runs in JS on `view.base` and
  is drawn in place of the image while the dialog is open. The server re-applies
  the same math on confirm, so preview and result agree (see "Adjust math").
- **No backdrop dimming for this dialog.** The `#dialog` overlay keeps its
  modal click blocking but its `rgba(0,0,0,0.6)` background is disabled, so the
  canvas behind shows the preview at full brightness; the dialog box docks to the
  right edge and is narrower than usual so the image stays mostly visible.
- **PNG text chunks are copied verbatim** from the source entity (prompt/seed
  metadata preserved, no adjust record), like Upscale/Resize.
- **Settings persist** under a new `adjust` key in ui-state, written only after
  a successful adjust (`scheduleSaveUiState(0)`), like `upscale`/`resize`.
- **Hotkey `a`**, guarded like `u`/`i`: only while `$("dialog").hidden`.

## Adjust math (single source of truth, ported to JS verbatim)

Fixed pipeline order: temperature -> brightness -> contrast -> saturation, all
in 8-bit sRGB values (no linearisation), clamped to 0..255.

- temperature `t` in -100..100 (positive = warmer), `w = t/100`:
  gains `R = 1 + 0.28w`, `G = 1 - 0.05w`, `B = 1 - 0.28w`.
- brightness `b` multiplies all channels (`0.5..2`, 1 = neutral).
- contrast `c` pivots on mid-grey: `v = (v - 128) * c + 128` (`0.5..2`).
- saturation `s` blends toward luma: `v = lum + (v - lum) * s` (`0..2`),
  `lum = 0.299R + 0.587G + 0.114B` computed AFTER the previous stages.

### 1. `src/imagagen/adjust.py` (new module)

```python
"""Colour adjustment (brightness/contrast/saturation/temperature).

The frontend previews the same math in JS (canvas.js applyAdjust), so the
pipeline order and the constants below are shared, not negotiable.
"""

from __future__ import annotations

import numpy as np

LUMA = (0.299, 0.587, 0.114)


def temperature_gains(t: float) -> tuple[float, float, float]:
    """Colour-temperature channel gains; t in -100..100, positive = warm."""
    w = t / 100.0
    return (1.0 + 0.28 * w, 1.0 - 0.05 * w, 1.0 - 0.28 * w)


def adjust_array(arr: np.ndarray, brightness: float = 1.0, contrast: float = 1.0,
                 saturation: float = 1.0, temperature: float = 0.0) -> np.ndarray:
    """RGB uint8 (H,W,3) -> adjusted copy. Neutral params return an identical
    image; results are rounded and clamped to 0..255."""
    a = arr.astype(np.float32)
    gr, gg, gb = temperature_gains(temperature)
    a[..., 0] *= gr
    a[..., 1] *= gg
    a[..., 2] *= gb
    if brightness != 1.0:
        a *= brightness
    if contrast != 1.0:
        a = (a - 128.0) * contrast + 128.0
    if saturation != 1.0:
        lum = (a[..., 0] * LUMA[0] + a[..., 1] * LUMA[1] + a[..., 2] * LUMA[2])
        a = lum[..., None] + (a - lum[..., None]) * saturation
    return np.clip(np.round(a), 0.0, 255.0).astype(np.uint8)
```

### 2. `Canvas.import_adjusted` in `src/imagagen/canvas.py`

Mirror `import_resized` (add `self._adjust_counter = 0` next to
`_resize_counter` in the constructor):

```python
    def import_adjusted(self, png: bytes, info: dict,
                        mask: np.ndarray) -> tuple[str, str]:
        """Register an adjusted RGB PNG as a new ``adjust:{n}`` entity and
        make it the displayed image. Mirrors ``import_resized``: the previous
        image is pinned (restorable thumbnail) and the new entity is pinned as
        well. Returns ``(prev_image_id, adjust_image_id)``."""
        with self._lock:
            if self._current is None:
                raise ValueError("cannot adjust an empty canvas")
            prev_id = self._current
            eid = f"adjust:{self._adjust_counter}"
            self._adjust_counter += 1
            self._images[eid] = CanvasImage(
                id=eid, png=png, info=dict(info),
                image=_decode_png(png), mask=mask,
            )
            self._pin_locked(prev_id)
            self._pin_locked(eid)
            self._enter_entity_locked(eid)
            return prev_id, eid
```

### 3. `AdjustBody` + `POST /api/adjust` in `src/imagagen/app.py`

`AdjustBody` next to `ResizeBody` (limits identical to the dialog sliders):

```python
class AdjustBody(BaseModel):
    brightness: float = Field(default=1.0, ge=0.5, le=2.0)
    contrast: float = Field(default=1.0, ge=0.5, le=2.0)
    saturation: float = Field(default=1.0, ge=0.0, le=2.0)
    temperature: float = Field(default=0.0, ge=-100.0, le=100.0)
```

Endpoint right after `canvas_resize` (import `adjust_array` from `.adjust`):

```python
    @app.post("/api/adjust")
    def canvas_adjust(body: AdjustBody) -> dict:
        """Colour-adjust the displayed image into a NEW canvas entity.
        Crop-style: the pre-adjust image stays pinned as a restorable
        thumbnail, the result becomes current. Whole image (the mask is
        carried over unchanged); synchronous, no GPU lock."""
        if not canvas.has_image():
            return JSONResponse({"error": "canvas is empty"}, status_code=400)
        src = canvas.image
        mask = canvas.mask
        assert src is not None and mask is not None
        src_info = canvas.entity_info(canvas.current_id()) or {}

        out_arr = adjust_array(src, body.brightness, body.contrast,
                               body.saturation, body.temperature)
        pnginfo = PngImagePlugin.PngInfo()
        for k, v in src_info.items():
            pnginfo.add_text(k, v)
        buf = BytesIO()
        Image.fromarray(out_arr).save(buf, format="PNG", pnginfo=pnginfo)
        new_h, new_w = out_arr.shape[:2]
        try:
            prev_id, eid = canvas.import_adjusted(buf.getvalue(), src_info,
                                                  mask.copy())
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        return {
            "ok": True,
            "prev_image_id": prev_id,
            "adjust_image_id": eid,
            "prev_url": f"/api/canvas/image.png?id={prev_id}",
            "adjust_url": f"/api/canvas/image.png?id={eid}",
            "width": new_w,
            "height": new_h,
        }
```

## Frontend

### 1. Toolbar button + hotkey (`index.html`, `app.js`)

After `#btn-resize`:

```html
<button id="btn-adjust" class="mini" title="Adjust brightness, contrast, saturation and colour temperature into a new image (A)"><u>A</u>djust</button>
```

```javascript
$("btn-adjust").onclick = () => openAdjustDialog();
```

Hotkey, after the `i` line in the keydown handler:

```javascript
  else if ((e.key === "a" || e.key === "A") && $("dialog").hidden) $("btn-adjust").onclick();
```

### 2. Live preview in `canvas.js`

`view.adjust` is an offscreen canvas (preview size <= `view.w x view.h`) drawn
instead of `view.base`; `null` means no preview.

```javascript
  adjust: null, // offscreen canvas: live Adjust-dialog preview of view.base,
  // drawn in place of the image while the dialog is open (app.js sets it);
  // purely visual -- view.base and the server copy are untouched
```

In `viewRedraw`, replace the base draw:

```javascript
  if (view.adjust) ctx.drawImage(view.adjust, 0, 0, view.w, view.h);
  else if (view.base) ctx.drawImage(view.base, 0, 0);
```

In `viewRefresh`, clear it with the other per-entity state (next to
`view.crop = null;`): `view.adjust = null;`.

Preview helpers (math mirrors `imagagen/adjust.py` exactly; the Uint8Clamped
buffer rounds/clamps on assignment, so the preview can differ from the server
result by at most 1 LSB per channel -- at zoom >= 4 `viewRedraw` disables
smoothing and a downscaled preview reads blocky, which is fine for a preview):

```javascript
// the dialog's live preview never needs more than this many pixels: a huge
// canvas is downscaled for the preview (the confirm run works on full res)
const ADJUST_MAX_PREVIEW_PX = 2000000;

const adjustGains = (t) => {
  const w = t / 100;
  return [1 + 0.28 * w, 1 - 0.05 * w, 1 - 0.28 * w];
};

// in-place colour adjust of an ImageData buffer, same pipeline as
// imagagen/adjust.py: temperature -> brightness -> contrast -> saturation
function applyAdjust(data, p) {
  const [gr, gg, gb] = adjustGains(p.temperature);
  const b = p.brightness, c = p.contrast, s = p.saturation;
  for (let i = 0; i < data.length; i += 4) {
    let r = data[i] * gr, g = data[i + 1] * gg, bl = data[i + 2] * gb;
    r *= b; g *= b; bl *= b;
    r = (r - 128) * c + 128;
    g = (g - 128) * c + 128;
    bl = (bl - 128) * c + 128;
    if (s !== 1) {
      const lum = r * 0.299 + g * 0.587 + bl * 0.114;
      r = lum + (r - lum) * s;
      g = lum + (g - lum) * s;
      bl = lum + (bl - lum) * s;
    }
    data[i] = r; data[i + 1] = g; data[i + 2] = bl; // Uint8Clamped: clamps+rounds
  }
}

// rebuild the preview from view.base (p = null clears it)
function setAdjustPreview(p) {
  if (!p || !view.base || !view.has) {
    view.adjust = null;
    viewRedraw();
    return;
  }
  const cap = ADJUST_MAX_PREVIEW_PX / (view.w * view.h);
  const k = cap < 1 ? Math.sqrt(cap) : 1;
  const pw = Math.max(1, Math.round(view.w * k));
  const ph = Math.max(1, Math.round(view.h * k));
  const c = document.createElement("canvas");
  c.width = pw; c.height = ph;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(view.base, 0, 0, pw, ph);
  const img = ctx.getImageData(0, 0, pw, ph);
  applyAdjust(img.data, p);
  ctx.putImageData(img, 0, 0);
  view.adjust = c;
  viewRedraw();
}
```

### 3. Dialog (`app.js`)

```javascript
function addAdjustThumbs(r) {
  if (!state.thumbs.some((t) => t.image_id === r.prev_image_id)) {
    state.thumbs.push({ image_id: r.prev_image_id, url: r.prev_url,
                        adjust: true });
  }
  state.thumbs.push({ image_id: r.adjust_image_id, url: r.adjust_url,
                      adjust: true });
  state.currentThumb = state.thumbs.length - 1;
  currentEntityId = r.adjust_image_id;
  renderThumbs();
}
```

```javascript
// neutral values: what the dialog's Reset button restores (NOT the values the
// dialog was opened with, which are the persisted last-used ones)
const ADJUST_NEUTRAL = { brightness: 1, contrast: 1, saturation: 1,
                         temperature: 0 };

async function openAdjustDialog() {
  if (!view.has) { setStatus("Nothing to adjust yet", true); return; }
  const a = state.adjust;
  const rows = []; // [key, input, valueLabel]
  // 1.00 for the float sliders, a plain integer for temperature
  const fmt = (key, v) =>
    key === "temperature" ? String(Math.round(+v)) : (+v).toFixed(2);
  const row = (label, key, min, max, step, title) => {
    const inp = el("input", { class: `adj-${key}`, type: "range",
      min: String(min), max: String(max), step: String(step),
      value: String(a[key]), title });
    const out = el("b", {}, fmt(key, inp.value));
    inp.addEventListener("input", () => {
      out.textContent = fmt(key, inp.value);
      schedulePreview();
    });
    rows.push([key, inp, out]);
    return el("label", {}, label, inp, out);
  };

  const body = el("div", { class: "adjust-dialog" },
    row("Brightness", "brightness", 0.5, 2, 0.01, "multiplies every channel (1 = unchanged)"),
    row("Contrast", "contrast", 0.5, 2, 0.01, "spreads or compresses values around mid-grey (1 = unchanged)"),
    row("Saturation", "saturation", 0, 2, 0.01, "0 = greyscale, 1 = unchanged, above 1 = more colourful"),
    row("Temperature", "temperature", -100, 100, 1, "colour temperature: + warmer, - cooler"),
    el("div", { class: "adj-foot" },
      el("button", { class: "mini adj-reset", type: "button",
        title: "Reset all sliders to neutral" }, "Reset")));

  const params = () => Object.fromEntries(
    rows.map(([key, inp]) => [key, parseFloat(inp.value)]));
  // rAF-throttled: slider drags fire faster than a canvas-wide pass can run
  let raf = 0;
  const schedulePreview = () => {
    if (raf) return;
    raf = requestAnimationFrame(() => { raf = 0; setAdjustPreview(params()); });
  };
  body.querySelector(".adj-reset").onclick = () => {
    for (const [key, inp, out] of rows) {
      inp.value = String(ADJUST_NEUTRAL[key]);
      out.textContent = fmt(key, inp.value);
    }
    schedulePreview();
  };
  schedulePreview(); // opens with the persisted values already applied

  openDialog("Adjust", body, async () => {
    const p = params();
    try {
      await forceSync(); // the server adjusts OUR current image
      const resp = await api("/api/adjust", p);
      state.adjust = p;
      scheduleSaveUiState(0);
      addAdjustThumbs(resp);
      await viewRefresh(); // viewRefresh clears view.adjust
      setStatus(`Adjusted ${resp.width}\u00d7${resp.height}`);
      return true;
    } catch (e) {
      dialogError(`adjust failed: ${e.message}`);
      return false;
    }
  }, "Adjust", () => {
    // every close path (Cancel button, Escape, backdrop click): drop the
    // preview and the transparent-backdrop class
    setAdjustPreview(null);
    $("dialog").classList.remove("live");
  });
  $("dialog").classList.add("live"); // no dimming backdrop, box docked right
}
```

`openDialog` clears a stale class at its start, so no other dialog can inherit
the transparent backdrop even if a dialog is replaced without closing:

```javascript
  $("dialog").classList.remove("live");
```

### 4. Thumbnail flag (`app.js renderThumbs`)

Add an `adjust` branch to the thumbnail title chain (before `t.upload`):

```javascript
            : t.adjust
              ? `adjusted image${dims} (click to restore)`
```

### 5. Styling (`style.css`)

```css
/* adjust dialog: slider rows with a live value label */
.adjust-dialog { display: flex; flex-direction: column; gap: 0.55rem; }
#dialog-body .adjust-dialog label { display: flex; flex-direction: column; gap: 0.2rem; }
#dialog-body .adjust-dialog label b { color: #eee; font-size: 0.8rem; }
#dialog-body .adj-foot { display: flex; justify-content: flex-end; }

/* the Adjust dialog previews its effect on the canvas behind it: the backdrop
   stays transparent (no dimming of the preview) and the box docks to the right
   so the image stays visible. It still blocks canvas clicks: the dialog is
   modal, only the dimming is gone. */
#dialog.live {
  background: transparent;
  justify-content: flex-end;
  padding: 1rem 1.25rem;
}
#dialog.live #dialog-box { width: min(340px, 80vw); }
```

### 6. UI state persistence

`app.js` state:

```javascript
  // last-used Adjust dialog settings (persisted in ui-state; the dialog
  // reads them on open, a successful adjust writes them back). Neutral
  // defaults: 1/1/1 and temperature 0.
  adjust: { brightness: 1, contrast: 1, saturation: 1, temperature: 0 },
```

`readUiState()` (keys already match the server model):

```javascript
    adjust: {
      brightness: state.adjust.brightness, contrast: state.adjust.contrast,
      saturation: state.adjust.saturation, temperature: state.adjust.temperature,
    },
```

`applyUiState()` (finite-number guard like the seg knobs):

```javascript
  if (Number.isFinite(st.adjust?.brightness)) state.adjust.brightness = st.adjust.brightness;
  if (Number.isFinite(st.adjust?.contrast)) state.adjust.contrast = st.adjust.contrast;
  if (Number.isFinite(st.adjust?.saturation)) state.adjust.saturation = st.adjust.saturation;
  if (Number.isFinite(st.adjust?.temperature)) state.adjust.temperature = st.adjust.temperature;
```

`uistate.py`:

```python
class AdjustSettings(BaseModel):
    """Last-used Adjust dialog settings (same limits as ``AdjustBody``)."""

    brightness: float = Field(default=1.0, ge=0.5, le=2.0)
    contrast: float = Field(default=1.0, ge=0.5, le=2.0)
    saturation: float = Field(default=1.0, ge=0.0, le=2.0)
    temperature: float = Field(default=0.0, ge=-100.0, le=100.0)
```

and on `UiState`:

```python
    # last-used Adjust dialog settings (the dialog reads them on open and
    # writes them back after a successful adjust, like upscale/resize)
    adjust: AdjustSettings = Field(default_factory=AdjustSettings)
```

## Tests

### `tests/unit/test_adjust.py`

- Neutral params return a pixel-identical image.
- `brightness=2` on `(20,30,40)` -> `(40,60,80)`; `brightness=0.5` clamps at 0.
- `saturation=0` -> all channels equal to the luma of the post-temperature/
  brightness/contrast values (grey).
- `temperature=100` raises R and lowers B, `temperature=-100` the inverse.
- `contrast=2` on 128 stays 128, on 200 moves away from 128, clamped at 255.
- Output dtype `uint8`, shape unchanged, input array not modified in place.

### `tests/integration/test_adjust_api.py` (pattern of `test_resize_api.py`)

- Adjust a 200x150 solid canvas with `brightness=2`: result PNG is 200x150 and
  its pixel equals `(40,60,80)`; `width`/`height` in the response match.
- Two thumbnails exist afterwards (`/api/canvas/image.png?id=prev` serves the
  unchanged source; the current canvas is the adjusted one).
- Mask survives unchanged: `/api/mask.png` after the adjust equals the mask
  posted before it.
- Source `parameters` text chunk is carried over to the result PNG.
- Empty canvas -> 400; `brightness=3` -> 422.

### `tests/ui/test_adjust_ui.py` (pattern of `test_resize_ui.py`)

- `#btn-adjust` opens the dialog titled "Adjust"; hotkey `a` opens it too.
- While open, `#dialog` has the `live` class and a transparent backdrop:
  `getComputedStyle($("dialog")).backgroundColor === "rgba(0, 0, 0, 0)"`.
- Moving a slider sets `view.adjust` (non-null) and its pixel matches the
  expected adjusted colour within 1 LSB (read via
  `view.adjust.getContext('2d').getImageData(0,0,1,1).data`).
- Cancel clears the preview (`view.adjust === null`) and creates no thumbnail.
- Confirm creates 2 thumbnails, selects the result, and `/api/canvas.png`
  shows the adjusted pixel.
- Settings persist: adjust with `brightness=1.5`, reload, reopen the dialog,
  the slider reads `1.5`.

## Verification

- `pytest tests/unit/test_adjust.py tests/integration/test_adjust_api.py`
- `pytest tests/ui/test_adjust_ui.py` (mock server)
- Full suite before committing.

## Layout stability (found while verifying)

The new toolbar button widens the toolbar row, and the row re-wraps
(`#toolbar { flex-wrap: wrap }`) at the moment the first image appears: the
zoom readout goes from empty to "316%". That re-wrap resizes `#canvas-holder`
AFTER `viewRefresh()` fitted the image, and the `ResizeObserver` only re-sizes
the `<canvas>` backing store on the next frame -- inside that window the bitmap
is CSS-clamped to the new box, so the screen <-> canvas mapping drifts and a
click lands several canvas px off (it made several existing canvas UI tests
fail). Two fixes:

- `style.css`: `#zoom-label { min-width: 3.5em; text-align: right; }` reserves
  the readout's widest text, so the toolbar row width no longer changes when
  the image appears (no re-wrap, no holder resize).
- `canvas.js canvasPoint()`: heal a stale backing store before mapping the
  pointer, so a click can never land at the wrong canvas px regardless of what
  changed the holder box (toolbar wrap, sidebar drag, late ui-state restore):

```javascript
  const box = c.getBoundingClientRect();
  if (Math.abs(box.width * view.dpr - c.width) > 1 ||
      Math.abs(box.height * view.dpr - c.height) > 1) viewResize();
  const r = c.getBoundingClientRect();
```

## Decisions

1. Slider ranges: brightness/contrast 0.5-2, saturation 0-2, temperature
   -100..100 (neutral midpoints land on the slider).
2. The result copies the source PNG chunks verbatim and records NOTHING about
   the adjust, so the image keeps its original prompt/seed metadata.
