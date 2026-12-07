# Canvas resize tool plan

Add a toolbar button that opens a dialog to resize the current canvas image into a new entity/thumbnail, with aspect-preserving scaling (Lanczos) and optional blank-area fill.

## Design decisions

- The tool is a **dialog button** (like Upscale), not a canvas tool (unlike Crop). It creates a new `resize:{n}` entity; the previous image stays restorable as a pinned thumbnail.
- Two scaling modes:
  - **Touch outside** (`cover`): scale up/down so the image covers the target rectangle, then center-crop the overhang.
  - **Touch inside** (`fit`): scale so the image fits entirely inside the target, centered by default; remaining canvas is filled with a color.
- In fit mode the user can choose:
  - a **solid color** from a color button (default `#ffffff`), or
  - **Auto**: average color of the two source-image edges that border the blank bars (the edges orthogonal to the constrained dimension).
- **Offset** slider (-100..100, only in fit mode): maps placement from flush-left (`px=0`) to flush-right (`px=1`), with 0 = centered. Positive = right, negative = left.
- The mask is carried over:
  - cover mode → `cover_crop_mask`
  - fit mode → `fit_ar` + `resize_shift_mask`, blank areas filled with mask value `0`
- PNG text chunks (parameters / metadata) are copied from the source entity to the result, exactly like Upscale.
- Width/height default to the current canvas size on first open; afterwards restored from `ui-state.json`.
- Hotkey `i` opens the dialog (guarded so it does not fire while another dialog is open).
- Dialog settings persist in `ui-state.json` under a new `resize` key, written after a successful resize.
- No GPU lock is needed; the operation is pure PIL/numpy and runs synchronously in the request handler.

## Backend

### 1. Request/response models in `src/imagagen/app.py`

Add next to `UpscaleBody`:

```python
class ResizeBody(BaseModel):
    width: int = Field(..., ge=8, le=MAX_SIDE_HARD_LIMIT)
    height: int = Field(..., ge=8, le=MAX_SIDE_HARD_LIMIT)
    scaling: str = "cover"          # "cover" | "fit"
    color: str = "#ffffff"          # hex fill color (fit mode only)
    auto_color: bool = False        # override color with edge average
    offset: int = Field(default=0, ge=-100, le=100)
```

The endpoint returns the same shape as `/api/upscale`:

```python
{
    "ok": True,
    "prev_image_id": prev_id,
    "resize_image_id": eid,
    "prev_url": f"/api/canvas/image.png?id={prev_id}",
    "resize_url": f"/api/canvas/image.png?id={eid}",
    "width": new_w,
    "height": new_h,
}
```

### 2. New endpoint `POST /api/resize`

Pattern after `canvas_upscale`:

```python
@app.post("/api/resize")
def canvas_resize(body: ResizeBody) -> dict:
    if not canvas.has_image():
        return JSONResponse({"error": "canvas is empty"}, status_code=400)
    if body.scaling not in ("cover", "fit"):
        return JSONResponse({"error": "scaling must be 'cover' or 'fit'"}, ...)

    src = canvas.image          # np.ndarray RGB
    info = canvas.entity_info(canvas.current_id()) or {}
    mask = canvas.mask

    out_arr, out_mask = _resize_image(src, mask, body)

    # encode PNG with copied text chunks
    pnginfo = PngInfo()
    for k, v in info.items():
        pnginfo.add_text(k, v)
    buf = BytesIO()
    Image.fromarray(out_arr).save(buf, format="PNG", pnginfo=pnginfo)

    prev_id, eid = canvas.import_resized(buf.getvalue(), info, out_mask)
    return { ... }
```

### 3. Resize helper `imagagen/canvas.py` or `imagagen/resize.py`

Implement the core resize logic. Reuse existing helpers `fit_ar`, `resize_shift_mask`, `cover_crop_mask`.

```python
def _edge_average_color(img: np.ndarray, axis_edges: tuple[str, str]) -> tuple[int, int, int]:
    """Average of the pixels along the named image edges.
    axis_edges is e.g. ('top','bottom') or ('left','right')."""
    h, w = img.shape[:2]
    parts = []
    for edge in axis_edges:
        if edge in ('top', 'bottom'):
            parts.append(img[0, :, :] if edge == 'top' else img[-1, :, :])
        else:
            parts.append(img[:, 0, :] if edge == 'left' else img[:, -1, :])
    stacked = np.concatenate(parts, axis=0)
    return tuple(int(v) for v in stacked.mean(axis=0))


def _resize_image(src: np.ndarray, mask: np.ndarray, body: ResizeBody):
    W, H = body.width, body.height
    src_pil = Image.fromarray(src)
    if body.scaling == "cover":
        s = max(W / src.shape[1], H / src.shape[0])
        sw, sh = max(W, int(round(src.shape[1] * s))), max(H, int(round(src.shape[0] * s)))
        resized = src_pil.resize((sw, sh), Image.LANCZOS)
        x0, y0 = (sw - W) // 2, (sh - H) // 2
        out = np.asarray(resized.crop((x0, y0, x0 + W, y0 + H)))
        out_mask = cover_crop_mask(mask, W, H)
        return out, out_mask

    # fit mode
    px = 0.5 + body.offset / 200.0
    sw, sh, ox, oy = fit_ar(src.shape[1], src.shape[0], W, H, px=px, py=0.5)
    resized = src_pil.resize((sw, sh), Image.LANCZOS)

    if body.auto_color:
        # constrained dimension determines which edges border the bars
        if W / H > src.shape[1] / src.shape[0]:
            fill = _edge_average_color(src, ('top', 'bottom'))
        else:
            fill = _edge_average_color(src, ('left', 'right'))
    else:
        fill = _hex_to_rgb(body.color)

    canvas = Image.new("RGB", (W, H), fill)
    canvas.paste(resized, (ox, oy))
    out = np.asarray(canvas)
    out_mask = resize_shift_mask(mask, sw, sh, ox, oy, W, H)
    return out, out_mask
```

### 4. `Canvas.import_resized`

Add in `src/imagagen/canvas.py`, analogous to `import_upscaled`:

```python
def import_resized(self, png: bytes, info: dict, mask: np.ndarray) -> tuple[str, str]:
    with self._lock:
        if self._current is None:
            raise ValueError("cannot resize an empty canvas")
        prev_id = self._current
        eid = f"resize:{self._resize_counter}"
        self._resize_counter += 1
        self._images[eid] = CanvasImage(
            id=eid, png=png, info=dict(info),
            image=_decode_png(png), mask=mask,
        )
        self._pin_locked(prev_id)
        self._pin_locked(eid)
        self._enter_entity_locked(eid)
        return prev_id, eid
```

Add `_resize_counter` to the `Canvas` constructor and to `__getstate__`/`__setstate__` so it survives server restarts.

## Frontend

### 1. Toolbar button

In `src/imagagen/static/index.html`, add immediately after `#btn-upscale`:

```html
<button id="btn-resize" class="mini" title="resize the current image into a new one: pick the output size, scaling mode and fill colour">Resize</button>
```

Wire it in `src/imagagen/static/app.js`:

```javascript
$("btn-resize").onclick = () => openResizeDialog();
```

### 2. UI state defaults

Add to `state` in `app.js`:

```javascript
resize: { width: 0, height: 0, scaling: "cover", color: "#ffffff",
          autoColor: false, offset: 0 },
```

(Width/height are populated from the current canvas size when the dialog opens; `0` is the "not yet set" sentinel.)

### 3. Persisted model in `src/imagagen/uistate.py`

```python
class ResizeSettings(BaseModel):
    width: int = Field(default=0, ge=0, le=MAX_SIDE_HARD_LIMIT)
    height: int = Field(default=0, ge=0, le=MAX_SIDE_HARD_LIMIT)
    scaling: str = "cover"
    color: str = "#ffffff"
    auto_color: bool = False
    offset: int = Field(default=0, ge=-100, le=100)

    @field_validator("scaling")
    @classmethod
    def _scaling_name(cls, v: str) -> str:
        if v not in ("cover", "fit"):
            raise ValueError("scaling must be 'cover' or 'fit'")
        return v
```

Add `resize: ResizeSettings = Field(default_factory=ResizeSettings)` to `UiState`, and round-trip it in `app.js` `readUiState` / `applyUiState`.

### 4. Dialog implementation

Implement `openResizeDialog()` in `app.js`, mirroring `openUpscaleDialog()`:

- Body contains:
  - Width / Height number inputs.
  - Scaling `<select>` with options `cover` ("Touch outside") and `fit` ("Touch inside").
  - Fit-only block (disabled when scaling is `cover`):
    - Color `<input type="color">` + "Auto" radio pair.
    - Offset range slider (-100..100) with live value label.
  - Live preview line showing resulting image placement / crop (e.g. `200×150 → 512×512 · fit · 200×150 centered · fill #rrggbb`).
- On confirm:
  - Validate `width`/`height` 8..16384.
  - `await forceSync()`.
  - POST `/api/resize`.
  - Add thumbnails (prev + result, result selected), `await viewRefresh()`.
  - Save settings to `state.resize` and `scheduleSaveUiState(0)`.
  - Close dialog.

Reuse `addUpscaleThumbs`-style helper `addResizeThumbs(r)` or generalize it.

### 5. Styling

Add to `src/imagagen/static/style.css`:

```css
.resize-dialog { display: flex; flex-direction: column; gap: 0.55rem; }
#dialog-body .resize-row { display: flex; gap: 0.5rem; align-items: end; }
#dialog-body .resize-row label { flex: 1; min-width: 0; }
#dialog-body .resize-fit-block { margin-top: 0.3rem; }
#dialog-body .resize-fit-block:disabled { opacity: 0.5; }
```

## Tests

### 1. Integration tests `tests/integration/test_resize_api.py`

- Resize a 200×150 canvas to 512×512:
  - `cover` → result is exactly 512×512; source aspect preserved; mask cropped accordingly.
  - `fit` → result is exactly 512×512; image is 512×384 (or similar) centered; blank bars filled with chosen color; mask scaled and centered.
- `fit` + `auto_color` verifies the fill matches the average of the expected source edges.
- `fit` + `offset` verifies the image is shifted left/right and the fill areas change size.
- Metadata carry-over: source `parameters` chunk survives on the result.
- Empty canvas → 400 error.

### 2. UI tests `tests/ui/test_resize_ui.py`

- Toolbar button opens the resize dialog.
- Scaling mode toggles enable/disable the fit-only block.
- Confirm creates a new thumbnail and the pre-resize image stays restorable.
- Dialog settings persist across reload (ui-state.json).

## Decisions (confirmed)

1. **Default width/height** — first open uses current canvas size; later opens restore persisted `ui-state.json` values.
2. **Hotkey** — `i`.
3. **Auto color** — average of the two source-image edges that border the blank bars.
4. **Mask fill in fit mode** — `0` (unmasked).
5. **Width/height limits** — 8..16384, matching upscale target size limits.
