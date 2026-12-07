"""Browser tests for copy / paste with a floating selection (Chromium).

Covers what only a real browser can verify: the toolbar wiring (Clone moved
to O, Copy = C, Paste = V, Ctrl+C / Ctrl+V), the copy rectangle, the floating
selection's lifecycle (drop, handles, erase, crop, apply, cancel, undo) and
the rule that the selection is an OVERLAY -- the server's canvas only changes
when it is applied.
"""

import io

import httpx
from conftest import (
    canvas_px,
    dot,
    flush,
    screen_pos,
    set_canvas,
    stroke,
    wait_until,
)
from PIL import Image

BG = (20, 30, 40)
PATCH = (240, 220, 10)  # the copied area: a bright 40x40 square at (10,10)


def _open(page, base):
    page.goto(base)
    assert page.is_visible("#tool-copy")
    page.wait_for_function("brushNames.length >= 1")


def _upload(base, img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with httpx.Client(base_url=base, timeout=10) as c:
        assert c.post("/api/canvas/upload", content=buf.getvalue()).status_code == 200


def _show(page, base, w=200, h=150):
    """Two-tone image on the server canvas, rendered in the UI."""
    img = Image.new("RGB", (w, h), BG)
    for x in range(10, 50):
        for y in range(10, 50):
            img.putpixel((x, y), PATCH)
    _upload(base, img)
    page.evaluate("viewRefresh()")
    page.wait_for_function("document.getElementById('canvas').hidden === false")


def _canvas_size(base):
    with httpx.Client(base_url=base, timeout=10) as c:
        r = c.get("/api/canvas.png")
        if r.status_code == 404:
            return None
        return Image.open(io.BytesIO(r.content)).size


def _active(pid):
    return f"document.getElementById('{pid}').classList.contains('active')"


def _copy(page, base, x0=10, y0=10, x1=50, y1=50):
    """Drag the copy rectangle (x0,y0) -> (x1,y1)."""
    page.keyboard.press("y")
    page.mouse.move(*screen_pos(page, x0, y0))
    page.mouse.down()
    page.mouse.move(*screen_pos(page, x1, y1), steps=5)
    page.mouse.up()
    assert wait_until(lambda: page.evaluate("view.clip") is not None)


def _paste(page, x, y):
    page.keyboard.press("e")
    page.mouse.click(*screen_pos(page, x, y))
    assert page.evaluate("view.sel") is not None


def _sel_state(page):
    return page.evaluate(
        "view.sel ? {sw: Math.round(view.sel.sw), sh: Math.round(view.sel.sh),"
        " angle: view.sel.angle} : null"
    )


def test_copy_paste_toolbar_and_hotkeys(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)

    # C arms the clone tool, Y the copy tool, E the paste tool
    page.keyboard.press("c")
    assert page.evaluate(_active("tool-clone"))
    page.keyboard.press("y")
    assert page.evaluate(_active("tool-copy"))
    page.keyboard.press("e")
    assert page.evaluate(_active("tool-paste"))
    page.keyboard.press("p")
    assert page.evaluate(_active("tool-crop"))
    # Ctrl+C / Ctrl+V no longer arm anything: the browser clipboard is not
    # ours to hijack, so the crop tool stays active
    page.keyboard.press("Control+c")
    assert not page.evaluate(_active("tool-copy"))
    page.keyboard.press("Control+v")
    assert not page.evaluate(_active("tool-paste"))
    assert not page.evaluate(_active("tool-clone"))  # plain C, not Ctrl+C

    # copy / paste use no brush: all four brush controls are disabled
    for sel in ("#brush-color", "#brush-size", "#brush-screen", "#brush-opacity"):
        assert page.evaluate(f"document.querySelector('{sel}').disabled"), f"{sel} not disabled"
    page.keyboard.press("d")
    for sel in ("#brush-size", "#brush-screen", "#brush-opacity"):
        assert not page.evaluate(f"document.querySelector('{sel}').disabled"), f"{sel} disabled"

    # paste has nothing to drop until an area was copied: the button stays
    # clickable but says so instead of arming the tool
    assert not page.evaluate("document.getElementById('tool-paste').disabled")
    page.click("#tool-paste")
    assert page.text_content("#status-line") == "Copy a region first"
    assert not page.evaluate(_active("tool-paste"))
    _copy(page, base)
    page.click("#tool-paste")
    assert page.evaluate(_active("tool-paste"))


def test_copy_stores_the_area_only(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base, 10, 10, 50, 90)

    clip = page.evaluate("view.clip ? {w: view.clip.w, h: view.clip.h} : null")
    assert clip == {"w": 40, "h": 80}
    # copying changes nothing on the canvas (no new entity, no pixels touched)
    assert _canvas_size(base) == (200, 150)
    assert canvas_px(base, 100, 100) == BG
    assert page.evaluate("view.sel") is None
    assert "Copied 40" in page.text_content("#status-line")


def test_paste_drop_is_an_overlay_until_applied(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 150, 100)

    sel = _sel_state(page)
    assert sel["sw"] == 40 and sel["sh"] == 40
    # centred on the click
    assert page.evaluate("[Math.round(view.sel.cx), Math.round(view.sel.cy)]") == [150, 100]
    # the apply / discard pair is there, flanking the selection's centre
    # (#sel-actions itself is a zero-size anchor, so check the buttons)
    assert page.is_visible("#sel-ok") and page.is_visible("#sel-cancel")

    # the labels must not wrap: the buttons shrink-to-fit inside a ZERO-size
    # anchor, so without white-space: nowrap the text breaks after the glyph
    # and overflows the button box (checked with the labels visible)
    def fits():
        return page.evaluate(
        "(() => ['sel-ok', 'sel-cancel'].map((id) => {"
        " const e = document.getElementById(id);"
        " return [e.scrollWidth <= e.clientWidth, e.scrollHeight <= e.clientHeight]; }))()"
    )

    # the pair drops its labels when it would cover the selection's handles
    # (a 40 px selection at this zoom), and shows them on a wide one
    def word_display():
        return page.evaluate(
            "getComputedStyle(document.querySelector('#sel-ok .sel-word')).display"
        )
    assert page.evaluate(
        "document.getElementById('sel-actions').classList.contains('compact')"
    )
    assert word_display() == "none"
    page.evaluate("view.sel.sw = 300; viewRedraw()")
    assert not page.evaluate("document.getElementById('sel-actions').classList.contains('compact')")
    assert word_display() != "none"
    assert fits() == [[True, True], [True, True]]
    page.evaluate("view.sel.sw = 40; viewRedraw()")
    assert fits() == [[True, True], [True, True]]

    # the drop is an overlay only: the server's canvas is untouched
    page.evaluate("forceSync()")
    assert canvas_px(base, 150, 100) == BG

    # Apply composites it (with one draw-undo step) and leaves paste mode
    page.click("#sel-ok")
    assert wait_until(lambda: page.evaluate("view.sel") is None)  # async: snapshot first
    assert page.evaluate("Tools.current") == "copy"
    page.evaluate("forceSync()")
    assert wait_until(lambda: canvas_px(base, 150, 100) == PATCH)
    assert _canvas_size(base) == (200, 150)

    page.keyboard.press("Control+z")
    flush(page)  # undo re-dirties asynchronously
    assert wait_until(lambda: canvas_px(base, 150, 100) == BG)


def test_paste_cancel_discards(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 150, 100)

    page.click("#sel-cancel")
    assert page.evaluate("view.sel") is None
    assert page.is_hidden("#sel-ok")
    # discarding leaves paste mode, exactly like applying does
    assert page.evaluate(_active("tool-copy"))
    page.evaluate("forceSync()")
    assert canvas_px(base, 150, 100) == BG

    # Esc discards too (and leaves paste mode the same way)
    _paste(page, 150, 100)
    page.keyboard.press("Escape")
    assert page.evaluate("view.sel") is None
    assert page.evaluate(_active("tool-copy"))


def test_selection_handles_resize_and_rotate(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 100, 75)  # 40x40 at (80..120, 55..95)

    # right-edge handle: moves that edge, the left edge stays put
    page.mouse.move(*screen_pos(page, 120, 75))
    page.mouse.down()
    page.mouse.move(*screen_pos(page, 150, 75), steps=5)
    page.mouse.up()
    sel = _sel_state(page)
    assert sel["sw"] == 70
    assert page.evaluate("[Math.round(view.sel.cx), Math.round(view.sel.sh)]") == [115, 40]

    # top-left corner: free rotation around the centre
    before = _sel_state(page)["angle"]
    page.mouse.move(*screen_pos(page, 80, 55))
    page.mouse.down()
    page.mouse.move(*screen_pos(page, 115, 60), steps=5)
    page.mouse.up()
    after = _sel_state(page)["angle"]
    assert after != before
    assert abs(after) <= 2 * 3.141592653589793

    # bottom-right corner: aspect-locked scale, opposite corner pinned
    page.evaluate("view.sel.angle = 0")
    page.evaluate("view.sel.sw = 40; view.sel.sh = 40; view.sel.cx = 100; view.sel.cy = 75")
    page.mouse.move(*screen_pos(page, 120, 55))
    page.mouse.down()
    page.mouse.move(*screen_pos(page, 160, 35), steps=5)
    page.mouse.up()
    sel = _sel_state(page)
    assert sel["sw"] == sel["sh"]  # the aspect (1:1) is preserved
    assert sel["sw"] > 40
    # the pinned bottom-left corner did not move
    assert page.evaluate(
        "[view.sel.cx - view.sel.sw / 2, view.sel.cy + view.sel.sh / 2]"
    ) == [80, 95]

    # the canvas never changed while all this happened
    assert _canvas_size(base) == (200, 150)


def test_ctrl_picker_samples_the_blended_selection(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 150, 100)  # selection covers world (130,80)..(170,120)
    page.keyboard.press("d")  # draw tool; ctrl+click = colour picker
    page.evaluate("Tools.state.brush.color = '#123456'")

    # inside the selection: pick the SELECTION's colour, not the base behind it
    dot(page, 150, 100, ctrl=True)
    assert page.evaluate("Tools.state.brush.color") == "#f0dc0a"

    # off the selection: the picker still reads the plain background
    page.evaluate("Tools.state.brush.color = '#123456'")
    dot(page, 60, 120, ctrl=True)
    assert page.evaluate("Tools.state.brush.color") == "#141e28"

    # a pick is not a stroke: the selection and the base are untouched
    assert page.evaluate(
        "view.sel.img.getContext('2d').getImageData(20, 20, 1, 1).data.slice(0, 4).join(',')"
    ) == "240,220,10,255"
    assert canvas_px(base, 150, 100) == BG


def test_draw_on_selection_and_shift_erase(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 150, 100)  # local (0,0) is world (130,80)

    def alpha(lx, ly):
        return page.evaluate(
            "([x, y]) => view.sel.img.getContext('2d').getImageData(x, y, 1, 1).data[3]",
            [lx, ly],
        )

    assert alpha(20, 20) == 255

    # a normal draw paints ON the selection (in its frame), not on the canvas.
    # Off the exact centre: the apply / discard pair sits there (and only its
    # buttons eat clicks, see #sel-actions)
    page.keyboard.press("d")
    page.evaluate("Tools.state.brush.color = '#ff0000'; Tools.state.brush.size = 20")
    stroke(page, [[140, 90]])
    assert alpha(10, 10) == 255
    assert page.evaluate(
        "([x, y]) => view.sel.img.getContext('2d').getImageData(x, y, 1, 1).data.slice(0, 3)",
        [10, 10],
    ) == [255, 0, 0]
    assert canvas_px(base, 140, 90) == BG

    # shift draws as an eraser: the affected pixels lose their alpha
    dot(page, 140, 90, shift=True)
    assert alpha(10, 10) == 0
    assert alpha(2, 2) == 255  # untouched corner
    assert canvas_px(base, 140, 90) == BG

    # Apply keeps the erased pixels transparent
    page.click("#sel-ok")
    assert wait_until(lambda: page.evaluate("view.sel") is None)
    page.evaluate("forceSync()")
    assert canvas_px(base, 140, 90) == BG
    assert canvas_px(base, 132, 82) == PATCH


def test_crop_and_clone_target_the_selection(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 100, 75)  # 40x40 at (80..120, 55..95)

    # crop with an active selection crops the SELECTION, not the canvas
    page.keyboard.press("p")
    page.mouse.move(*screen_pos(page, 90, 60))
    page.mouse.down()
    page.mouse.move(*screen_pos(page, 110, 90), steps=5)
    page.mouse.up()
    sel = _sel_state(page)
    assert sel == {"sw": 20, "sh": 30, "angle": 0}
    assert _canvas_size(base) == (200, 150)
    assert page.evaluate("[Math.round(view.sel.cx), Math.round(view.sel.cy)]") == [100, 75]

    # clone samples the SELECTION: paint a marker colour on it, then clone
    # from that point (the canvas under the target is the plain BG, so a
    # source that leaked to the canvas would show up as BG). Coordinates are
    # inside the CROPPED selection: 20x30 at (90..110, 60..90)
    page.keyboard.press("d")
    page.evaluate("Tools.state.brush.color = '#ff0000'; Tools.state.brush.size = 12")
    stroke(page, [[94, 66]])  # local (4, 6)
    page.keyboard.press("c")
    page.keyboard.down("Control")
    page.mouse.move(*screen_pos(page, 94, 66))
    page.mouse.down()
    page.mouse.up()
    page.keyboard.up("Control")
    page.evaluate("Tools.state.clone.size = 12")
    stroke(page, [[104, 82]])  # local (14, 22)
    rgb = page.evaluate(
        "(() => { const d = view.sel.img.getContext('2d').getImageData(14, 22, 1, 1).data;"
        " return [d[0], d[1], d[2]]; })()"
    )
    assert rgb == [255, 0, 0]
    assert canvas_px(base, 104, 82) == BG  # the canvas never saw any of it


def test_stroke_preview_lands_on_the_selection(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 100, 75)  # 40x40 at (80..120, 55..95)

    def screen_rgb(x, y):
        """The device pixel of the DISPLAY canvas at canvas px (x, y)."""
        return page.evaluate(
            """([x, y]) => {
                const c = document.getElementById('canvas');
                const dx = Math.round((view.ox + x * view.scale) * view.dpr);
                const dy = Math.round((view.oy + y * view.scale) * view.dpr);
                const d = c.getContext('2d').getImageData(dx, dy, 1, 1).data;
                return [d[0], d[1], d[2]];
            }""",
            [x, y],
        )

    page.keyboard.press("d")
    page.evaluate("Tools.state.brush.color = '#ff0000'; Tools.state.brush.size = 20")
    page.mouse.move(*screen_pos(page, 94, 66))  # selection-local (14, 16)
    page.mouse.down()
    page.mouse.move(*screen_pos(page, 98, 70), steps=4)

    # the live preview rides ON the selection: the stroke point is red there...
    assert screen_rgb(94, 66) == [255, 0, 0]
    # ...and not as a second copy offset by half the selection's size (the
    # preview layer's origin is its centre, not its top-left): the matching
    # point of that offset copy is (114, 91) and must still be the plain
    # selection image (the patch colour), not the stroke colour
    assert screen_rgb(114, 91) == list(PATCH)

    page.mouse.up()
    # the commit lands in the selection image, not on the canvas
    rgb = page.evaluate(
        "(() => { const d = view.sel.img.getContext('2d').getImageData(14, 16, 1, 1).data;"
        " return [d[0], d[1], d[2]]; })()"
    )
    assert rgb == [255, 0, 0]
    page.evaluate("forceSync()")
    assert canvas_px(base, 94, 66) == BG


def test_erase_preview_is_live(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 100, 75)  # 40x40 patch at (80..120, 55..95)

    def screen_rgb(x, y):
        return page.evaluate(
            """([x, y]) => {
                const c = document.getElementById('canvas');
                const dx = Math.round((view.ox + x * view.scale) * view.dpr);
                const dy = Math.round((view.oy + y * view.scale) * view.dpr);
                const d = c.getContext('2d').getImageData(dx, dy, 1, 1).data;
                return [d[0], d[1], d[2]];
            }""",
            [x, y],
        )

    assert screen_rgb(94, 66) == list(PATCH)  # the selection covers it

    page.keyboard.press("d")
    page.evaluate("Tools.state.brush.size = 20")
    page.mouse.move(*screen_pos(page, 94, 66))  # selection-local (14, 16)
    page.keyboard.down("Shift")
    page.mouse.down()

    # the erase is visible WHILE dragging: the hole reveals the canvas image
    # (the preview layer replaces the selection image, it is not blitted on
    # top of it, where lowering its alpha would show nothing)
    assert screen_rgb(94, 66) == list(BG)
    assert screen_rgb(84, 60) == list(PATCH)  # outside the brush: intact

    page.mouse.up()
    page.keyboard.up("Shift")
    a = page.evaluate(
        "([x, y]) => view.sel.img.getContext('2d').getImageData(x, y, 1, 1).data[3]",
        [14, 16],
    )
    assert a == 0
    assert screen_rgb(94, 66) == list(BG)  # the commit matches the preview


def test_paste_mode_moves_the_selection_and_cursors(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 100, 75)  # 40x40 at (80..120, 55..95)

    def cursor():
        return page.evaluate("document.getElementById('canvas').style.cursor")

    # in paste mode the body is draggable: the cursor says move
    page.mouse.move(*screen_pos(page, 90, 65))
    assert cursor() == "move"

    # dragging it MOVES the selection instead of dropping a new copy
    page.mouse.move(*screen_pos(page, 100, 75))  # its centre
    page.mouse.down()
    page.mouse.move(*screen_pos(page, 110, 85), steps=3)
    assert page.evaluate("[Math.round(view.sel.cx), Math.round(view.sel.cy)]") == [110, 85]
    page.mouse.move(*screen_pos(page, 120, 95), steps=3)
    page.mouse.up()
    assert page.evaluate("[Math.round(view.sel.cx), Math.round(view.sel.cy)]") == [120, 95]
    assert _sel_state(page)["sw"] == 40  # same selection, just moved

    # handle cursors, on the moved selection (100..140, 75..115)
    for x, y, want in [
        (140, 95, "ew-resize"),  # right edge
        (100, 95, "ew-resize"),  # left edge
        (120, 75, "ns-resize"),  # top edge
        (120, 115, "ns-resize"),  # bottom edge
        (100, 75, "grabbing"),  # top-left corner (rotate)
        (140, 115, "grabbing"),  # bottom-right corner (rotate)
        (140, 75, "nesw-resize"),  # top-right corner (aspect scale)
        (100, 115, "nesw-resize"),  # bottom-left corner (aspect scale)
    ]:
        page.mouse.move(*screen_pos(page, x, y))
        assert cursor() == want, f"({x},{y})"

    # the "move" cursor is limited to the selection's body: outside it the
    # canvas keeps its default cursor (the point stays clear of the apply /
    # discard pair, which covers a band across the selection's middle)
    page.mouse.move(*screen_pos(page, 170, 130))
    assert cursor() == ""
    page.mouse.move(*screen_pos(page, 105, 110))  # inside, off the buttons
    assert cursor() == "move"
    # leaving paste mode drops it back to the CSS default (crosshair)
    page.keyboard.press("d")
    assert cursor() == ""

    # and the move drag keeps working with the paste tool re-armed: inside
    # the selection a drag moves it, a click OUTSIDE it drops a new copy
    page.keyboard.press("e")
    page.mouse.move(*screen_pos(page, 120, 95))
    page.mouse.down()
    page.mouse.move(*screen_pos(page, 130, 95), steps=3)
    page.mouse.up()
    assert page.evaluate("[Math.round(view.sel.cx), Math.round(view.sel.cy)]") == [130, 95]

    # a click OUTSIDE the active selection no longer drops a new copy: the
    # selection stays where the user positioned it and the status line says
    # what has to happen first
    page.mouse.click(*screen_pos(page, 160, 120))
    assert page.evaluate("[Math.round(view.sel.cx), Math.round(view.sel.cy)]") == [130, 95]
    assert page.evaluate("document.getElementById('status-line').textContent") == (
        "Apply or cancel active selection first"
    )

    # discarding frees the tool again: re-arming paste, the next click drops
    # a new copy (discarding itself left the copy tool, like Apply does)
    page.keyboard.press("Escape")
    assert page.evaluate("view.sel") is None
    page.keyboard.press("e")
    page.mouse.click(*screen_pos(page, 160, 120))
    assert page.evaluate("[Math.round(view.sel.cx), Math.round(view.sel.cy)]") == [160, 120]


def test_selection_survives_tool_switch_and_dies_with_the_view(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 150, 100)

    for key in ("d", "s", "c", "m", "p"):
        page.keyboard.press(key)
        assert page.evaluate("view.sel") is not None, f"lost on {key}"

    # a new server-side view (new entity here) drops the floating selection,
    # while the copied area survives (it is the client's own buffer)
    set_canvas(base, 120, 100, BG)
    page.evaluate("viewRefresh()")
    page.wait_for_function("document.getElementById('canvas').hidden === false")
    assert page.evaluate("view.sel") is None
    assert page.is_hidden("#sel-ok")
    assert page.evaluate("view.clip") is not None


def test_selection_flip_buttons(page, server):
    base, _ = server
    _open(page, base)

    # a patch with four DISTINCT corners, so a flip is visible on the canvas
    corners = {(10, 10): (255, 0, 0), (49, 10): (0, 255, 0),
               (10, 49): (0, 0, 255), (49, 49): (255, 255, 255)}
    img = Image.new("RGB", (200, 150), BG)
    for (x, y), c in corners.items():
        img.putpixel((x, y), c)
    _upload(base, img)
    page.evaluate("viewRefresh()")
    page.wait_for_function("document.getElementById('canvas').hidden === false")

    _copy(page, base)
    _paste(page, 30, 30)  # selection rect (10..50, 10..50)

    # the flip pair is centred on the same anchor, above / below the pair
    geo = page.evaluate(
        "(() => { const r = (id) => document.getElementById(id).getBoundingClientRect();"
        " const a = r('sel-actions'), h = r('sel-flip-h'), v = r('sel-flip-v');"
        " const cx = (a.left + a.right) / 2;"
        " return [Math.abs((h.left + h.right) / 2 - cx) < 1,"
        " Math.abs((v.left + v.right) / 2 - cx) < 1,"
        " h.bottom <= a.top, v.top >= a.bottom, h.width > 0, v.width > 0]; })()"
    )
    assert geo == [True, True, True, True, True, True]

    # the flip labels follow the same fit rule as apply / discard: glyphs only
    # on a small selection (this one), full labels once the row fits
    def flip_word():
        return page.evaluate(
            "getComputedStyle(document.querySelector('#sel-flip-h .sel-word')).display"
        )
    assert flip_word() == "none"
    page.evaluate("view.sel.sw = 300; viewRedraw()")
    assert flip_word() != "none"
    assert "H-flip" in page.evaluate("document.getElementById('sel-flip-h').textContent")
    assert "V-flip" in page.evaluate("document.getElementById('sel-flip-v').textContent")
    page.evaluate("view.sel.sw = 40; viewRedraw()")
    assert flip_word() == "none"

    def apply_sel():
        page.click("#sel-ok")
        assert wait_until(lambda: page.evaluate("view.sel") is None)
        page.evaluate("forceSync()")  # the composite reaches the server async

    # H-flip: left <-> right
    page.click("#sel-flip-h")
    apply_sel()
    assert canvas_px(base, 10, 10) == (0, 255, 0)
    assert canvas_px(base, 49, 10) == (255, 0, 0)
    assert canvas_px(base, 10, 49) == (255, 255, 255)
    assert canvas_px(base, 49, 49) == (0, 0, 255)

    page.keyboard.press("Control+z")
    flush(page)
    assert wait_until(lambda: canvas_px(base, 10, 10) == (255, 0, 0))

    # V-flip: top <-> bottom (the copied area is still loaded)
    _paste(page, 30, 30)
    page.click("#sel-flip-v")
    apply_sel()
    assert canvas_px(base, 10, 10) == (0, 0, 255)
    assert canvas_px(base, 49, 10) == (255, 255, 255)
    assert canvas_px(base, 10, 49) == (255, 0, 0)
    assert canvas_px(base, 49, 49) == (0, 255, 0)

    # flipping edits the SELECTION only: discarding leaves the image untouched
    page.keyboard.press("Control+z")
    flush(page)
    assert wait_until(lambda: canvas_px(base, 10, 10) == (255, 0, 0))
    _paste(page, 30, 30)
    page.click("#sel-flip-h")
    page.click("#sel-flip-v")
    page.keyboard.press("Escape")
    assert page.evaluate("view.sel") is None
    page.evaluate("forceSync()")
    assert canvas_px(base, 10, 10) == (255, 0, 0)
    assert canvas_px(base, 49, 49) == (255, 255, 255)


def test_selection_history_undo_redo_until_merge(page, server):
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base)
    _paste(page, 150, 100)  # local (0,0) is world (130,80)

    def hist():
        return page.evaluate("[view.sel.hist.undo.length, view.sel.hist.redo.length]")

    def sel_rgb(lx, ly):
        return page.evaluate(
            "([x, y]) => { const d = view.sel.img.getContext('2d')"
            ".getImageData(x, y, 1, 1).data; return [d[0], d[1], d[2]]; }",
            [lx, ly],
        )

    def centre():
        return page.evaluate("[Math.round(view.sel.cx), Math.round(view.sel.cy)]")

    def undo_disabled():
        return page.evaluate("document.getElementById('btn-undo').disabled")

    # the undo pair follows the OPEN selection: nothing edited yet, nothing
    # to undo (the canvas draw stack underneath is deliberately out of reach)
    assert "Undo selection" in page.text_content("#btn-undo")
    assert undo_disabled()
    assert hist() == [0, 0]

    # a body drag is one step; undo moves the selection back
    page.mouse.move(*screen_pos(page, 150, 100))  # the centre (anchor gap)
    page.mouse.down()
    page.mouse.move(*screen_pos(page, 144, 94), steps=3)
    page.mouse.up()
    assert centre() == [144, 94]
    assert hist() == [1, 0]
    assert not undo_disabled()
    page.keyboard.press("Control+z")
    assert wait_until(lambda: centre() == [150, 100])
    assert hist() == [0, 1]
    assert undo_disabled()
    assert page.text_content("#btn-undo") == "↩ Undo selection"

    # a brush stroke on the selection lands on the SAME history (the redo
    # branch of the undone move dies with it) and the canvas stays untouched
    page.keyboard.press("d")
    page.evaluate("Tools.state.brush.color = '#ff0000'; Tools.state.brush.size = 20")
    stroke(page, [[140, 90]])  # local (10,10)
    assert sel_rgb(10, 10) == [255, 0, 0]
    assert hist() == [1, 0]

    # a selection crop is the second step (world rect 140..160, 85..115;
    # the red blob moves to local (0..10, 0..15) around new local (5,10))
    page.keyboard.press("p")
    page.mouse.move(*screen_pos(page, 140, 85))
    page.mouse.down()
    page.mouse.move(*screen_pos(page, 160, 115), steps=5)
    page.mouse.up()
    assert _sel_state(page) == {"sw": 20, "sh": 30, "angle": 0}
    assert sel_rgb(5, 10) == [255, 0, 0]
    assert hist() == [2, 0]

    # a flip is the third
    page.click("#sel-flip-h")
    assert hist() == [3, 0]
    assert sel_rgb(14, 10) == [255, 0, 0]  # mirrored

    # undo / redo walk back and forth through all three kinds of edit
    page.keyboard.press("Control+z")  # un-flip
    assert wait_until(lambda: hist() == [2, 1])
    assert sel_rgb(5, 10) == [255, 0, 0]
    page.keyboard.press("Control+y")  # re-flip
    assert wait_until(lambda: hist() == [3, 0])
    assert sel_rgb(14, 10) == [255, 0, 0]
    page.keyboard.press("Control+z")  # undo flip...
    page.keyboard.press("Control+z")  # ...then the crop: 40x40 with the stroke
    assert wait_until(lambda: hist() == [1, 2])
    assert _sel_state(page) == {"sw": 40, "sh": 40, "angle": 0}
    assert sel_rgb(10, 10) == [255, 0, 0]
    page.keyboard.press("Control+z")  # undo the stroke: pristine patch again
    assert wait_until(lambda: hist() == [0, 3])
    assert sel_rgb(10, 10) == list(PATCH)
    assert undo_disabled()

    # redo everything back to the cropped, flipped, painted state
    page.keyboard.press("Control+y")
    page.keyboard.press("Control+y")
    page.keyboard.press("Control+y")
    assert wait_until(lambda: hist() == [3, 0])
    assert _sel_state(page) == {"sw": 20, "sh": 30, "angle": 0}
    assert sel_rgb(14, 10) == [255, 0, 0]

    # the whole ride left the server canvas untouched: all of it is ONE
    # draw-undo step once applied
    page.evaluate("forceSync()")
    assert canvas_px(base, 154, 95) == BG
    page.click("#sel-ok")
    assert wait_until(lambda: page.evaluate("view.sel") is None)
    page.evaluate("forceSync()")
    assert wait_until(lambda: canvas_px(base, 154, 95) == (255, 0, 0))
    assert canvas_px(base, 144, 95) == PATCH
    assert page.evaluate("document.getElementById('btn-undo').disabled") is False
    assert "Undo draw" in page.text_content("#btn-undo")

    # one Ctrl+Z undoes the ENTIRE paste, internal history and all
    page.keyboard.press("Control+z")
    flush(page)
    assert wait_until(lambda: canvas_px(base, 154, 95) == BG)
    assert canvas_px(base, 144, 95) == BG
    assert canvas_px(base, 20, 20) == PATCH  # the copied source is intact


def test_selection_renders_crisp_pixels_at_high_zoom(page, server):
    """The selection overlay must NOT interpolate at high zoom.

    The base image is drawn nearest-neighbour once zoomed in (crisp blocks),
    so the selection blit has to follow the same rule: bilinear made the
    pasted patch bleed soft gradients into the crisp background around its
    internal edges.
    """
    base, _ = server
    _open(page, base)
    _show(page, base)
    # a clip with an INTERNAL hard edge: BG for local x < 10, PATCH from 10 on
    _copy(page, base, 0, 0, 60, 60)
    _paste(page, 100, 100)  # selection spans canvas 70..130; edge at x = 80

    # zoom past the crisp-pixel threshold and pin the view so the sampled
    # stretch is comfortably inside the display canvas
    page.evaluate("view.scale = 4; view.ox = 100; view.oy = 10; viewRedraw()")
    assert page.evaluate("view.scale") >= 4

    row = page.evaluate(
        """() => {
            const c = document.getElementById('canvas');
            const dy = Math.round((view.oy + 100 * view.scale) * view.dpr);
            const x0 = Math.round((view.ox + 72 * view.scale) * view.dpr);
            const x1 = Math.round((view.ox + 88 * view.scale) * view.dpr);
            const d = c.getContext('2d').getImageData(x0, dy, x1 - x0, 1).data;
            const out = [];
            for (let i = 0; i < d.length; i += 4) out.push([d[i], d[i+1], d[i+2]]);
            return out;
        }"""
    )

    def close(a, b):
        return sum(abs(x - y) for x, y in zip(a, b, strict=True))

    # every device pixel along the line is one of the two source colours --
    # a single blended pixel means the blit interpolated
    blended = [
        p for p in row if min(close(p, PATCH), close(p, BG)) > 30
    ]
    assert not blended, f"interpolated pixels: {blended[:6]}"
    # sanity: the line really does cross the edge (both colours present)
    assert any(close(p, BG) <= 30 for p in row)
    assert any(close(p, PATCH) <= 30 for p in row)




# ---------------- cursor-following previews ----------------

def _creep(page, x: float, y: float, dx: float, steps: int):
    """`steps` pointermove events of `dx` screen px each (sub-pixel creep).

    Playwright rounds real mouse coordinates to integers, so fractional
    clientX values -- what a trackpad or a 125%-scaled display delivers -- can
    only be injected as synthetic events, which is all the handler reads.
    """
    page.evaluate(
        """([x, y, dx, steps]) => {
            const c = document.getElementById('canvas');
            for (let k = 1; k <= steps; k++) {
                c.dispatchEvent(new PointerEvent('pointermove', {
                    clientX: x + dx * k, clientY: y, bubbles: true, pointerId: 1,
                }));
            }
        }""",
        [x, y, dx, steps],
    )


def _ghost_edges(page) -> tuple[float, float]:
    """Device-x of the paste ghost's left / right border lines."""
    return page.evaluate(
        """() => {
            const cl = view.clip;
            const gx = Math.round((view.cursor[0] - view.ox) / view.scale - cl.w / 2);
            return [(view.ox + gx * view.scale) * view.dpr,
                    (view.ox + (gx + cl.w) * view.scale) * view.dpr];
        }"""
    )


def _ring_left(page) -> float:
    """Device-x of the brush ring's leftmost point."""
    return page.evaluate(
        """() => {
            const cx = (view.cursor[0] - view.ox) / view.scale;
            const r = Tools.get().size / 2;
            return (view.ox + (cx - r) * view.scale) * view.dpr;
        }"""
    )


def _brightest(page, x0: float, x1: float) -> tuple[float, int]:
    """Device column + brightness of the whitest pixel on the cursor row inside
    the [x0, x1] device window (the 1-device-px white outlines are antialiased,
    so the peak is ~150-190 over the dark test image)."""
    return page.evaluate(
        """([x0, x1]) => {
            const c = document.getElementById('canvas');
            const y = Math.round(view.cursor[1] * view.dpr);
            const a = Math.max(0, Math.round(x0));
            const d = c.getContext('2d')
                  .getImageData(a, y, Math.round(x1) - a, 1).data;
            let best = -1, bi = 0;
            for (let i = 0; i < d.length; i += 4) {
                const m = Math.min(d[i], d[i+1], d[i+2]);
                if (m > best) { best = m; bi = i; }
            }
            return [a + bi / 4, best];
        }""",
        [x0, x1],
    )


def test_cursor_preview_follows_sub_pixel_moves(page, server):
    """Slow pointer motion keeps the placement previews under the cursor.

    The pointermove handler used to redraw only when the cursor had moved at
    least one SCREEN pixel -- a delta measured event to event, so sub-pixel
    steps never accumulated and the paste ghost / brush ring parked while the
    pointer kept creeping (precise placement became a lottery).
    """
    base, _ = server
    _open(page, base)
    _show(page, base)
    _copy(page, base, 10, 10, 50, 50)  # a 40x40 clip
    page.keyboard.press("e")  # paste armed, nothing dropped yet
    assert page.evaluate("view.sel") is None and page.evaluate("view.clip")

    x, y = screen_pos(page, 100, 100)
    page.mouse.move(x, y)
    cx = page.evaluate("view.cursor[0]")
    _, right = _ghost_edges(page)
    col, bright = _brightest(page, right - 3, right + 3)
    assert bright > 100 and abs(col - right) <= 1.5, f"ghost border at {col}, want {right}"

    # 40 events x 0.3 screen px = 12 screen px total, every step below the old
    # 1 px gate; the ghost (integer canvas px) lands ~3.5 canvas px further in
    _creep(page, x, y, 0.3, 40)
    assert abs(page.evaluate("view.cursor[0]") - (cx + 12.0)) < 0.01  # it moved
    _, right = _ghost_edges(page)
    col, bright = _brightest(page, right - 3, right + 3)
    assert bright > 100 and abs(col - right) <= 1.5, f"ghost border at {col}, want {right}"

    # the brush ring follows the same rule (its left edge is clear of the tool
    # badge, which is drawn to the right of the cursor)
    page.keyboard.press("d")
    page.mouse.move(x, y)
    want = _ring_left(page)
    col, bright = _brightest(page, want - 3, want + 3)
    assert bright > 100 and abs(col - want) <= 1.5, f"ring at {col}, want {want}"
    _creep(page, x, y, 0.3, 40)
    want = _ring_left(page)
    col, bright = _brightest(page, want - 3, want + 3)
    assert bright > 100 and abs(col - want) <= 1.5, f"ring at {col}, want {want}"
