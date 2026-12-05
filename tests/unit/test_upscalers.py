"""UpscalerManager sizing rules + the tiled combine grid (no GPU and no
upscaler weights needed: the model pass is replaced with a deterministic
nearest x4 so the tile PLACEMENT is verifiable exactly)."""

import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from imagagen.upscalers import (
    UpscaleAborted,
    UpscaleBusy,
    UpscaleError,
    UpscalerManager,
    cover_size,
    limit_size_by_one_dimension,
    split_grid,
)


class _Fake4x(UpscalerManager):
    """UpscalerManager whose "model" is a plain 4x nearest resize, so
    _model_pass's split/combine geometry can be checked exactly: every
    tile comes from the same source, so overlapping tiles agree and the
    feathered blend must reproduce the whole-image resize."""

    def _run_patch(self, desc, img: Image.Image) -> Image.Image:
        return img.resize((img.width * 4, img.height * 4), Image.NEAREST)


def test_dest_size_forge_rule():
    m = UpscalerManager.__new__(UpscalerManager)  # no state needed
    # int(w*scale)//8*8 (200x150 x2 -> 400x296, NOT 300)
    assert m.dest_size(200, 150, 2.0, 0) == (400, 296, 2.0)
    # max-side clamp via limit_size_by_one_dimention first
    assert m.dest_size(200, 150, 4.0, 256) == (256, 192, 1.28)
    # a scale whose //8*8 target sits below the source size runs no pass
    assert m.dest_size(100, 100, 1.02, 0) == (96, 96, 1.02)


def test_limit_size_by_one_dimension():
    assert limit_size_by_one_dimension(800, 600, 256) == (256, 192)
    assert limit_size_by_one_dimension(600, 800, 256) == (192, 256)
    assert limit_size_by_one_dimension(200, 100, 256) == (200, 100)


def test_cover_size_touches_outside():
    # landscape target from a square source: cover by width, crop height
    assert cover_size(64, 64, 128, 96) == (128, 128, 2.0)
    # portrait target: cover by height
    assert cover_size(64, 64, 96, 128) == (128, 128, 2.0)
    # exact aspect: no overhang
    assert cover_size(64, 32, 256, 128) == (256, 128, 4.0)
    # rounding is UP to a multiple of 8 and never below the target (the
    # scale mode's //8*8 rule would leave less than the target to crop
    assert cover_size(100, 100, 300, 200) == (304, 304, 3.0)
    for w, h, tw, th in ((100, 100, 300, 200), (512, 288, 1000, 700),
                         (33, 77, 512, 512)):
        pw, ph, s = cover_size(w, h, tw, th)
        assert pw >= tw and ph >= th and pw % 8 == 0 and ph % 8 == 0
        assert s == max(tw / w, th / h)


class _FakeDesc:
    """Stands in for a spandrel ImageModelDescriptor (4x model)."""

    scale = 4
    device = "cpu"
    dtype = None

    def to(self, device):
        return self

    def cpu(self):
        return self


def _fake4x_manager() -> UpscalerManager:
    m = UpscalerManager(Path("/nonexistent"), device=None)
    m._load = lambda uid: _FakeDesc()
    m._run_patch = lambda desc, img: img.resize(
        (img.width * 4, img.height * 4), Image.NEAREST)
    return m


def test_target_size_is_exact_and_centered():
    """Target-size mode: cover the box, then crop the overhang from the
    center (the fake 4x model lands exactly on the cover size, so no
    Lanczos fit blurs the coordinate encoding)."""
    m = _fake4x_manager()
    src = np.zeros((64, 64, 3), np.uint8)
    src[:, :, 0] = np.arange(64)[:, None]  # row index in the red channel
    out = m.run(src, "model.4x", 4.0, target=(256, 192))
    assert out.shape == (192, 256, 3)
    # cover size is 256x256, so 32 rows are cropped off top and bottom
    assert np.array_equal(out[:, 0, 0],
                          np.array([(32 + j) // 4 for j in range(192)]))


def test_target_size_builtins_and_downscale():
    m = UpscalerManager(Path("/nonexistent"), device=None)
    src = np.zeros((128, 128, 3), np.uint8)
    assert m.run(src, "Lanczos", 4.0, target=(64, 32)).shape == (32, 64, 3)
    assert m.run(src, "Nearest", 4.0, target=(200, 130)).shape == (130, 200, 3)


def test_target_size_hard_limit():
    m = UpscalerManager(Path("/nonexistent"), device=None)
    try:
        m.run(np.zeros((16, 16, 3), np.uint8), "Lanczos", 4.0,
              target=(20000, 16))
        raise AssertionError("expected UpscaleError")
    except UpscaleError as e:
        assert "side limit" in str(e)


def test_tiled_pass_reproduces_full_resize():
    """Regression: the combine grid must scale the tile ROW positions by
    the model's factor too (forge's newtiles.append([y * scale, ...]));
    without that the lower rows land at source-y offsets and the bottom
    of the result stays black. Also pins that the progress `total` matches
    the tile count actually processed (it used to be computed with the
    maximal overlap: 1720x720/tile 192/overlap 8 counted 119 but ran 40)."""
    m = _Fake4x.__new__(_Fake4x)
    m._abort = threading.Event()
    src = np.arange(96 * 128 * 3, dtype=np.uint8).reshape(96, 128, 3)
    img = Image.fromarray(src)
    for tile, overlap in ((32, 8), (48, 16), (48, 1)):
        events = []
        out, done = m._model_pass(None, img, tile, overlap,
                                  lambda d, t, ev=events: ev.append((d, t)),
                                  0, 0)
        assert out.size == (512, 384)
        want = np.asarray(img.resize((512, 384), Image.NEAREST))
        assert np.array_equal(np.asarray(out), want), (tile, overlap)
        # the pass processes exactly the number of tiles _tile_count
        # promises and reports each one (run() passes this count as total)
        assert done == events[-1][0] == len(events) == m._tile_count(
            128, 96, tile, overlap), (tile, overlap, events[-1])


def test_tile_count_matches_split_grid():
    m = UpscalerManager.__new__(UpscalerManager)
    # the reported-user-case: 1720x720, tile 192, overlap 8 -> 40 tiles
    g = split_grid(Image.new("RGB", (1720, 720)), 192, 192,
                   m._overlap(192, 8))
    assert m._tile_count(1720, 720, 192, 8) == 40 == \
        sum(len(row_imgs) for _y, _h, row_imgs in g.tiles)
    for w, h, tile, ov in ((512, 512, 192, 8), (100, 60, 40, 20),
                           (64, 64, 64, 8), (300, 300, 100, 50)):
        if m._tiles(w, h, tile):
            g = split_grid(Image.new("RGB", (w, h)), tile, tile,
                           m._overlap(tile, ov))
            assert m._tile_count(w, h, tile, ov) == \
                sum(len(row_imgs) for _y, _h, row_imgs in g.tiles), \
                (w, h, tile, ov)


def test_tiling_guards():
    m = UpscalerManager.__new__(UpscalerManager)
    # tiling only when the tile strictly splits the image
    assert m._tiles(128, 128, 127) and not m._tiles(128, 128, 128)
    assert not m._tiles(128, 128, 0)
    # overlap never reaches half a tile (split_grid stride stays positive)
    assert m._overlap(64, 64) == 32
    assert m._overlap(64, 8) == 8


def test_abort_check():
    m = UpscalerManager(Path("/nonexistent"), device=None)
    # no run in flight: request_abort reports that (but still latches the
    # flag, cleared by the NEXT run)
    assert m.request_abort() is False
    img = Image.fromarray(np.zeros((96, 128, 3), np.uint8))
    try:
        m._model_pass(None, img, 48, 16, None, 0, 0)
        raise AssertionError("expected UpscaleAborted")
    except UpscaleAborted:
        pass
    # built-in resizes have no tile boundary to abort at (they are fast)
    assert m.run(np.zeros((16, 16, 3), np.uint8), "Nearest", 2.0).shape[:2] \
        == (32, 32)


def test_abort_mid_tiled_run():
    m = _Fake4x.__new__(_Fake4x)
    m._abort = threading.Event()
    base_patch = m._run_patch
    n = []

    def patched(desc, img):
        out = base_patch(desc, img)
        n.append(out)
        if len(n) == 2:  # stop the run after two tiles
            m._abort.set()
        return out

    m._run_patch = patched
    img = Image.fromarray(np.zeros((96, 128, 3), np.uint8))
    try:
        m._model_pass(None, img, 48, 16, None, 0, 0)
        raise AssertionError("expected UpscaleAborted")
    except UpscaleAborted:
        pass
    assert len(n) == 2  # stopped at the next tile boundary, not earlier


def test_run_builtins_and_busy_lock():
    m = UpscalerManager(Path("/nonexistent"), device=None)
    arr = np.zeros((16, 16, 3), np.uint8)
    out = m.run(arr, "Nearest", 2.0)
    assert out.shape[:2] == (32, 32)
    try:
        m.run(arr, "no/such/model", 2.0)
        raise AssertionError("expected UpscaleError")
    except UpscaleError as e:
        assert "unknown upscaler" in str(e)

    # busy lock: while one run is in flight a second one is UpscaleBusy
    # (on a GPU server the endpoint's registry lock serializes first;
    # this guard covers the CPU/mock path)
    real_run = m._run
    started = threading.Event()
    release = threading.Event()

    def slow_run(*a, **k):
        started.set()
        release.wait(5)
        return real_run(*a, **k)

    got = []

    def first():
        try:
            m.run(arr, "Nearest", 2.0)
            got.append("first-ok")
        except Exception as e:  # pragma: no cover - must not happen
            got.append(f"first-{e}")

    def second():
        try:
            m.run(arr, "Nearest", 2.0)
            got.append("second-ok")
        except UpscaleBusy:
            got.append("second-busy")

    m._run = slow_run
    try:
        t1 = threading.Thread(target=first)
        t1.start()
        assert started.wait(2)
        t2 = threading.Thread(target=second)
        t2.start()
        time.sleep(0.1)
        release.set()
        t1.join(5)
        t2.join(5)
    finally:
        m._run = real_run
    assert "first-ok" in got and "second-busy" in got
