# Upscale dialog: target-size mode

## Goal

The Upscale dialog currently only scales by a factor (`Scale by` + optional
`Max side length`). Add a second mode, **Target size**, where the user types an
exact output `Width` x `Height`. The dialog offers the two modes as radio
buttons that double as the legends of two fieldsets; only the selected fieldset
is enabled.

Target-size geometry: **cover** ("touch outside") - scale the source
aspect-preservingly until it covers the whole target box, then center-crop the
overhang. The result is exactly the requested `Width` x `Height`.

## Backend: `src/imagagen/upscalers.py`

### New sizing helper

```python
def cover_size(w: int, h: int, tw: int, th: int) -> tuple[int, int, float]:
    """(pass_w, pass_h, cover_scale) for a target-size upscale: the model
    runs until the image COVERS tw x th ("touch outside"), the pass
    destination is rounded UP to a multiple of 8 so the final center crop
    always has enough pixels (scale mode's //8*8 rounds DOWN and could
    leave the image a few px short of the target)."""
    s = max(tw / w, th / h)
    return (max(tw, math.ceil(w * s / 8) * 8),
            max(th, math.ceil(h * s / 8) * 8), s)
```

### `run()` / `_run()`

`run()` gains a `target: tuple[int, int] | None = None` keyword (width,
height). It resolves the geometry and forwards explicit numbers to `_run()`:

```python
def run(self, arr, upscaler_id, scale=4.0, max_side=0, tile=192,
        tile_overlap=8, target=None, progress=None) -> np.ndarray:
    ...
    h, w = arr.shape[:2]
    if target is not None:
        tw, th = target
        if max(tw, th) > MAX_SIDE_HARD_LIMIT:
            raise UpscaleError(... same wording as the existing guard ...)
        dest_w, dest_h, _ = cover_size(w, h, tw, th)
    else:
        dest_w, dest_h, _ = self.dest_size(w, h, scale, max_side)
        if max(dest_w, dest_h) > MAX_SIDE_HARD_LIMIT:
            raise UpscaleError(... existing wording ...)
        tw = th = None
```

Move the hard-limit check into `run()` (it currently lives in `_run()`) and
change `_run()` to take `dest_w, dest_h, crop_to` instead of
`scale, max_side`:

```python
def _run(self, arr, upscaler_id, dest_w, dest_h, crop_to,
         tile, tile_overlap, progress):
```

Everything else in `_run()` is unchanged (pass schedule, tiling, the built-in
Lanczos/Nearest branch, the final `img.resize((dest_w, dest_h), LANCZOS)`).
Append the crop at the very end, after the fit resize:

```python
if crop_to is not None:
    cw, ch = crop_to
    x0, y0 = (img.width - cw) // 2, (img.height - ch) // 2
    img = img.crop((x0, y0, x0 + cw, y0 + ch))
```

Built-in Lanczos/Nearest in target mode go through the same path (resize to the
cover size, then crop) so `Nearest` keeps its pixel-grid behaviour.

Target smaller than the source is allowed: `cover_size` yields `s < 1`, the
pass schedule runs exactly one model pass (its existing "scale 1 still runs one
pass" rule) and the final resize + crop shrinks to the target.

## Backend: `src/imagagen/canvas.py`

`transform_mask` maps a mask with "fit inside, centered", which is NOT the
mapping a target-size upscale applies to the image. Add a cover/crop twin:

```python
def cover_crop_mask(mask: np.ndarray, W: int, H: int) -> np.ndarray:
    """mask (any size) -> (H, W) uint8: scale so it COVERS (W,H), then
    center-crop the overhang -- the mapping a target-size upscale applies
    to the image (transform_mask fits inside, which would not match)."""
    h, w = mask.shape[:2]
    if (w, h) == (W, H):
        return mask.copy()
    s = max(W / w, H / h)
    sw, sh = max(W, math.ceil(w * s)), max(H, math.ceil(h * s))
    m = Image.fromarray(mask, mode="L").resize((sw, sh), Image.LANCZOS)
    x0, y0 = (sw - W) // 2, (sh - H) // 2
    return np.asarray(m)[y0:y0 + H, x0:x0 + W].copy()
```

(`resize_shift_mask` cannot be reused: it does not support negative offsets.
`canvas.py` does not import `math` yet - add it.)

## Backend: `src/imagagen/app.py`

`UpscaleBody` gains (defaults keep every existing caller in scale mode):

```python
mode: str = "scale"  # "scale" | "size"
target_width: int = Field(default=0, ge=0, le=MAX_SIDE_HARD_LIMIT)
target_height: int = Field(default=0, ge=0, le=MAX_SIDE_HARD_LIMIT)
```

In `canvas_upscale`:

- Validate: `body.mode in ("scale", "size")`, else 400. In `"size"` mode both
  target sides must be `> 0`, else 400 (`"target width and height must be > 0"`).
- Compute the geometry once and use it for the `phase` message, the run and the
  mask:

```python
if body.mode == "size":
    target = (body.target_width, body.target_height)
    dw, dh = target
else:
    target = None
    dw, dh, _ = upscalers.dest_size(w, h, body.scale, body.max_side_length)
```

- Pass `target=target` to `upscalers.run(...)`; in size mode pass
  `max_side=0` (the max-side knob does not apply - the target is exact).
- Mask: `mask = cover_crop_mask(canvas.mask, new_w, new_h)` in size mode,
  otherwise the existing `transform_mask(canvas.mask, new_w, new_h)`.
- Everything else (GPU lock, abort/busy handling, PNG chunk copy,
  `import_upscaled`, response shape) is unchanged; the response's `width` /
  `height` are the exact target in size mode.

## Frontend: `src/imagagen/static/app.js`

`state.upscale` gains session settings: `mode: "scale"`, `targetW: 0`,
`targetH: 0` (0 = not filled in yet).

### Dialog layout

```
Upscaler            [combobox]
fieldset.ups-mode.ups-mode-scale   legend: (o) Scaling factor
    Scale by            [slider] 4
    Max side length [num] | Output size 1024x768
fieldset.ups-mode.ups-mode-size    legend: ( ) Target size
    Width [num] | Height [num]
    Output size  1024x768 - cover 1.33x, crops 51x0 px
Tile size (px) [num] | Overlap (px) [num]     (shared, outside both fieldsets)
```

The radios live inside the `<legend>` wrapped in a `<label>`, so clicking the
legend text toggles the mode (no separate label row needed):

```js
const modeScale = el("input", { type: "radio", name: "ups-mode",
  class: "ups-mode-scale-radio", value: "scale" });
const fsScale = el("fieldset", { class: "ups-mode ups-mode-scale" },
  el("legend", {}, el("label", {}, modeScale, "Scaling factor")), /* ... */);
```

Same shape for `modeSize` / `fsSize` (`.ups-mode-size-radio`). New inputs:
`.ups-tw`, `.ups-th` (`type: "number"`, `min: "8"`, `max: "16384"`, `step: "1"`)
and `.ups-size-dims` (the `<b>` output). Keep the existing classes
`.ups-scale`, `.ups-maxside`, `.ups-dims`, `.ups-tile`, `.ups-overlap` so the
existing UI tests keep working.

Mode switching:

```js
const applyMode = () => {
  const size = modeSize.checked;
  fsScale.disabled = size;
  fsSize.disabled = !size;
  updateDims();
};
modeScale.addEventListener("change", applyMode);
modeSize.addEventListener("change", applyMode);
```

Prefill on open: `modeScale.checked = u.mode !== "size"`; when
`u.targetW/u.targetH` are 0 seed them from the current scale-mode preview so
switching modes keeps the same output size:

```js
if (!u.targetW || !u.targetH) {
  const [dw, dh] = upscalePreviewDims(view.w, view.h, u.scale, u.maxSide);
  u.targetW = dw; u.targetH = dh;
}
```

Target preview (`updateSizeDims`, wired to `input` on `.ups-tw` / `.ups-th`):

```js
const s = Math.max(tw / view.w, th / view.h);
const cw = Math.max(tw, Math.ceil(view.w * s)), ch = Math.max(th, Math.ceil(view.h * s));
const crop = cw > tw || ch > th ? ` \u00b7 crops ${cw - tw}\u00d7${ch - th}` : "";
sizeDims.textContent = `${tw}\u00d7${th} \u00b7 ${s < 1 ? "shrink" : "cover"} ${s.toFixed(2)}\u00d7${crop}`;
```

Ok handler: read `mode = modeSize.checked ? "size" : "scale"`. In size mode
validate both inputs are finite integers in `[8, 16384]`
(`dialogError("target width/height must be between 8 and 16384")`), skip the
scale/max-side validation; in scale mode keep the existing validation. POST
`mode`, `target_width`, `target_height` alongside the existing fields, and
persist `u.mode`, `u.targetW`, `u.targetH` on success. Status line unchanged
(`Upscaled to WxH (upscaler)`).

## Frontend: `src/imagagen/static/style.css`

Next to the existing `.ups-dialog` rules:

```css
/* upscale dialog: the mode radios double as the fieldset legends */
#dialog-body fieldset.ups-mode {
  display: flex; flex-direction: column; gap: 0.55rem;
  margin: 0; padding: 0.15rem 0.6rem 0.6rem;
  border: 1px solid #3a3a3a; border-radius: 5px;
}
#dialog-body fieldset.ups-mode legend { font-size: 0.78rem; color: #9cf; padding: 0 0.3rem; }
#dialog-body fieldset.ups-mode legend label {
  display: flex; align-items: center; gap: 0.35rem; cursor: pointer;
}
#dialog-body fieldset.ups-mode:disabled { opacity: 0.5; }
```

(Same border/legend look as `.cfg-mode` so the two dialogs match and the UA
fieldset margins cannot shift the width.)

## Tests

`tests/unit/test_upscalers.py` (fake deterministic 4x model, no weights):

- `cover_size` math: landscape target from a square source, portrait target,
  exact-aspect target (no crop), rounding always >= target and a multiple of 8.
- target-size run returns EXACTLY `(tw, th)` for the built-in Lanczos and for
  the fake 4x model.
- crop is centered: fake model output encodes coordinates, assert the kept
  window is the center of the cover-sized image.
- target smaller than the source (downscale) returns the exact target.
- target side > `MAX_SIDE_HARD_LIMIT` raises `UpscaleError`.

`tests/ui/test_upscale_ui.py`:

- existing tests must pass unchanged (default mode is "Scaling factor", so
  `.ups-scale` stays enabled).
- new: the two radios toggle which fieldset is disabled
  (`fieldset.ups-mode-size.disabled`).
- new: typing Width/Height updates `.ups-size-dims` (cover/crop text).
- new: end-to-end size-mode run on the mock server - request e.g. 96x64 from a
  64x64 source, assert the new entity is exactly 96x64 and the thumbnail is
  created.

GPU smoke: extend `dev/smoke_upscale.py` with one target-size run (RealESRGAN
x4, 512x512 source -> 1024x768 target) and eyeball the output for a correct
center crop (no black borders, no stretch).

## Decisions taken

- Target mode returns the exact typed size; Forge's `//8*8` rule is dropped
  there (it exists for latent alignment, which upscaling does not need).
- Crop is always centered (no anchor control).
- Downscaling targets is allowed (one model pass, then shrink + crop).
- The mask follows the image (cover + center crop).
- `Max side length` is a scale-mode knob only; it is ignored in target mode.
