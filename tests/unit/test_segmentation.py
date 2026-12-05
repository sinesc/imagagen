"""Person mask generation (Phase 5 segmentation).

The MediaPipe segmenter is injected with fakes: these tests cover the
service's model discovery, class validation, union/alpha math, and the
canvas mask write, without mediapipe or a real .tflite file. The
real model + inference is exercised by dev/segmentation_check.py
and the (skipping) browser test in tests/ui/test_segmentation_ui.py.
"""

import numpy as np
import pytest
from PIL import Image

from imagagen.canvas import Canvas
from imagagen.segmentation import SegmentationError, SegmentationService


def _png(arr: np.ndarray) -> bytes:
    import io

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class FakeM:
    """Stands in for mediapipe's MatArray (has .numpy_view())."""

    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float32)

    def numpy_view(self):
        return self.arr


class FakeSegmenter:
    """Returns pre-baked per-class confidence masks for one model id."""

    def __init__(self, labels, confs):
        self.labels = list(labels)
        self.confs = confs
        self.segments = 0

    def segment(self, image):
        self.segments += 1
        return type("Out", (), {"confidence_masks": [FakeM(c) for c in self.confs]})

    def close(self):
        pass


def make_service(tmp_path, models):
    """models: {filename: (labels, confs)} -> service with a fake factory."""
    (tmp_path / "models/segmentation").mkdir(parents=True, exist_ok=True)
    for name in models:
        (tmp_path / "models/segmentation" / name).write_bytes(b"tflite")

    def factory(path):
        key = path.name
        labels, confs = models[key]
        return FakeSegmenter(labels, confs)

    return SegmentationService(tmp_path / "models/segmentation", segmenter_factory=factory)


# ---------------- list_models ----------------

def test_list_models_empty_dir(tmp_path):
    (tmp_path / "seg").mkdir()
    svc = SegmentationService(tmp_path / "seg", segmenter_factory=lambda p: None)
    assert svc.list_models() == []


def test_list_models_missing_dir(tmp_path):
    svc = SegmentationService(tmp_path / "nope", segmenter_factory=lambda p: None)
    assert svc.list_models() == []


def test_list_models_discovers_tflite_with_labels(tmp_path):
    svc = make_service(tmp_path, {
        "selfie_multiclass_256x256.tflite": (
            ["background", "hair", "body-skin", "face-skin", "clothes", "others"],
            [],
        ),
    })
    # non-tflite files are ignored
    (tmp_path / "models/segmentation/notes.txt").write_text("x")
    models = svc.list_models()
    assert [m.id for m in models] == ["selfie_multiclass_256x256.tflite"]
    m = models[0]
    assert m.name == "selfie_multiclass_256x256"
    assert m.labels == (
        "background", "hair", "body-skin", "face-skin", "clothes", "others")


def test_list_models_skips_unloadable(tmp_path):
    (tmp_path / "models/segmentation").mkdir(parents=True)
    (tmp_path / "models/segmentation/bad.tflite").write_bytes(b"x")
    (tmp_path / "models/segmentation/good.tflite").write_bytes(b"x")

    def factory(path):
        if path.name == "bad.tflite":
            raise RuntimeError("corrupt model")
        return FakeSegmenter(["background", "hair"], [[], []])

    svc = SegmentationService(tmp_path / "models/segmentation", segmenter_factory=factory)
    assert [m.id for m in svc.list_models()] == ["good.tflite"]


# ---------------- generate ----------------

def test_generate_unions_classes_by_max_confidence(tmp_path):
    H, W = 4, 5
    # two classes with overlapping support: the union must take the max
    hair = np.zeros((H, W), np.float32)
    hair[0, :3] = 0.5
    face = np.zeros((H, W), np.float32)
    face[0, 2] = 0.9  # overlaps hair's support at (0,2)
    face[3, 4] = 0.3  # above the 0.25 threshold (after peak-normalizing)
    svc = make_service(tmp_path, {
        "m.tflite": (["background", "hair", "face"], [[0.0], hair, face]),
    })
    rgb = np.zeros((H, W, 3), np.uint8)
    mask = svc.generate("m.tflite", ["hair", "face"], rgb)
    assert mask.shape == (H, W) and mask.dtype == np.uint8
    # binarized: every pixel whose union confidence clears the threshold is
    # FULLY opaque (no partial alpha), everything else is zero
    union = np.maximum(hair, face)
    expected = np.where(union > 0.25, 255, 0).astype(np.uint8)
    assert np.array_equal(mask, expected)
    assert mask[0, 2] == 255  # the overlap pixel (the peak)
    assert mask[0, 0] == 255  # hair at 0.5 -> above the cut -> opaque
    assert mask[3, 4] == 255  # 0.3 -> above the cut -> opaque
    assert mask[1, 1] == 0    # no class support here


def test_generate_threshold_binarizes_the_union(tmp_path):
    # at/below the cut -> transparent, above -> FULLY opaque (the raw
    # confidence is not kept as the alpha: a solid region only reaches
    # ~0.7-0.9, which would render the core semi-transparent)
    conf = np.zeros((2, 3), np.float32)
    conf[0, :] = [0.2, 0.8, 0.4]
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    mask = svc.generate("m.tflite", ["hair"], np.zeros((2, 3, 3), np.uint8))
    assert mask[0].tolist() == [0, 255, 255]
    assert mask[1].tolist() == [0, 0, 0]

    # a higher threshold drops the mid-confidence pixels as well
    mask = svc.generate("m.tflite", ["hair"], np.zeros((2, 3, 3), np.uint8),
                        threshold=0.6)
    assert mask[0].tolist() == [0, 255, 0]


def test_generate_threshold_zero_keeps_every_supporting_pixel(tmp_path):
    conf = np.zeros((1, 3), np.float32)
    conf[0] = [0.01, 0.5, 0.0]
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    mask = svc.generate("m.tflite", ["hair"], np.zeros((1, 3, 3), np.uint8),
                        threshold=0.0)
    assert mask[0].tolist() == [255, 255, 0]  # 0.01 > 0, exact 0 is not


def test_generate_feather_softens_the_edge_and_keeps_the_core(tmp_path):
    # a solid block with a hard edge: feathering must keep the interior
    # fully opaque and only soften the boundary
    conf = np.zeros((40, 40), np.float32)
    conf[10:30, 10:30] = 1.0
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    rgb = np.zeros((40, 40, 3), np.uint8)

    hard = svc.generate("m.tflite", ["hair"], rgb, feather=0.0)
    assert (hard[10:30, 10:30] == 255).all()
    assert hard[9, 9] == 0 and hard[30, 30] == 0  # hard edge

    soft = svc.generate("m.tflite", ["hair"], rgb, feather=3.0)
    assert soft[20, 20] == 255  # the core stays fully opaque
    assert soft[9, 20] > 0      # the edge feathered outwards
    assert soft[0, 20] == 0     # far outside stays unmasked
    assert int((soft > 0).sum()) > int((hard > 0).sum())  # feather grew the mask
    assert soft[10, 10] < 255   # the corner softened


def _mediapipe_field(grid: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resample a model grid the way MediaPipe hands the mask back.

    The real segmenter returns the mask at *input image* size, piecewise
    bilinear on its own grid with the knots at output px ``(i + 0.5) * scale``
    (measured: the breakpoints of the returned field sit at the centre of
    every output cell). Fakes must reproduce that, otherwise they describe a
    field the model can never produce - and a plain PIL resize puts its
    knots half a pixel elsewhere.
    """
    grid = np.clip(np.asarray(grid, dtype=np.float64), 0.0, 1.0)
    gh, gw = grid.shape
    sx, sy = width / gw, height / gh

    def axis(n_out: int, n_grid: int, s: float):
        u = np.clip(np.arange(n_out, dtype=np.float64) / s - 0.5, 0.0, n_grid - 1.0)
        lo = np.minimum(np.floor(u).astype(np.intp), n_grid - 2)
        return lo, u - lo, lo + 1

    x0, tx, x1 = axis(width, gw, sx)
    y0, ty, y1 = axis(height, gh, sy)
    tx, ty = tx[None, :], ty[:, None]
    top = grid[y0][:, x0] * (1.0 - tx) + grid[y0][:, x1] * tx
    bot = grid[y1][:, x0] * (1.0 - tx) + grid[y1][:, x1] * tx
    return (top * (1.0 - ty) + bot * ty).astype(np.float32)


def test_generate_shifts_mask_back_by_half_a_model_cell(tmp_path):
    # MediaPipe's mask grid sits half a model cell (W/512 px, H/512 px for
    # the 256px models) right/below the true image content; generate()
    # compensates, so the grid boundary between cell 127 and 128 of a
    # 1024x512 image (cell = 4 x 2 px) must land at x=510 / y=255.
    H, W = 512, 1024
    grid = np.zeros((256, 256), np.float32)
    grid[128:, 128:] = 1.0  # ON block: edges between grid cells 127 and 128
    conf = _mediapipe_field(grid, W, H)
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    mask = svc.generate("m.tflite", ["hair"], np.zeros((H, W, 3), np.uint8),
                        threshold=0.5)
    # vertical edge: content moves left by 1024/512 = 2 px -> ON from x=510
    assert mask[400, 509] == 0 and mask[400, 510] == 255
    # horizontal edge: content moves up by 512/512 = 1 px -> ON from y=255
    assert mask[254, 700] == 0 and mask[255, 700] == 255


def test_generate_renders_diagonal_edges_without_staircasing(tmp_path):
    # A 45-degree edge in the model grid used to come out as a stack of
    # one-cell steps (half a cell of positional error per step). The
    # sub-cell contour must keep the boundary on the ideal line instead.
    H = W = 1024  # model cell = 4 output px
    y, x = np.mgrid[0:256, 0:256].astype(np.float32)
    grid = np.clip(0.5 + (x - y) * 0.5, 0.0, 1.0)  # diagonal ramp, 1 cell wide
    conf = _mediapipe_field(grid, W, H)
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    mask = svc.generate("m.tflite", ["hair"], np.zeros((H, W, 3), np.uint8),
                        threshold=0.5)
    # first ON pixel per row along the diagonal stretch
    rows = np.arange(200, H - 200)
    edge = np.array([int(np.flatnonzero(mask[r] > 127)[0]) for r in rows])
    fit = np.polyfit(rows, edge, 1)
    dev = edge - np.polyval(fit, rows)
    assert abs(fit[0] - 1.0) < 0.02          # the edge really is diagonal
    assert dev.std() < 0.5 and np.abs(dev).max() <= 1.0  # was ~2.8 px (half a cell)
    # and the boundary is anti-aliased rather than hard-stepped
    assert int(((mask > 0) & (mask < 255)).sum()) > 0


def test_generate_small_image_uses_the_direct_threshold(tmp_path):
    # Below MODEL_INPUT_SIZE a model cell is smaller than an output pixel,
    # so the vectorized contour is skipped and the field is simply cut.
    conf = np.zeros((128, 128), np.float32)
    conf[32:96, 32:96] = 1.0
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    mask = svc.generate("m.tflite", ["hair"], np.zeros((128, 128, 3), np.uint8))
    assert set(np.unique(mask)) <= {0, 255}   # no anti-aliased edge pixels
    assert mask[64, 64] == 255 and mask[10, 10] == 0


def test_generate_holes_survive_the_vectorized_fill(tmp_path):
    # A plain polygon fill would paint every contour solid and close the
    # gap the shape leaves; the ring must stay a ring.
    H = W = 512
    grid = np.ones((256, 256), np.float32)
    grid[96:160, 96:160] = 0.0  # a hole between grid cells 95/96 and 159/160
    conf = _mediapipe_field(grid, W, H)
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    mask = svc.generate("m.tflite", ["hair"], np.zeros((H, W, 3), np.uint8),
                        threshold=0.5)
    assert mask[256, 256] == 0      # the hole stayed open
    assert mask[100, 256] == 255    # ... inside the surrounding shape


def test_generate_feather_rejects_out_of_range(tmp_path):
    conf = np.full((2, 2), 1.0, np.float32)
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    rgb = np.zeros((2, 2, 3), np.uint8)
    with pytest.raises(SegmentationError, match="feather must be between"):
        svc.generate("m.tflite", ["hair"], rgb, feather=-1)
    with pytest.raises(SegmentationError, match="feather must be between"):
        svc.generate("m.tflite", ["hair"], rgb, feather=1000)


def test_generate_threshold_rejects_out_of_range(tmp_path):
    conf = np.full((2, 2), 1.0, np.float32)
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    rgb = np.zeros((2, 2, 3), np.uint8)
    with pytest.raises(SegmentationError, match="threshold must be between"):
        svc.generate("m.tflite", ["hair"], rgb, threshold=1.5)


def test_generate_single_class_is_fully_opaque(tmp_path):
    conf = np.full((2, 2), 1.0, np.float32)
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    mask = svc.generate("m.tflite", ["hair"], np.zeros((2, 2, 3), np.uint8))
    assert (mask == 255).all()


def test_generate_sub_threshold_confidence_is_zero(tmp_path):
    # the real model scores ~0.017 (baseline) on every pixel for every
    # class: a run that never clears the threshold stays all zero (the
    # threshold runs on the raw confidence, so baseline noise can never
    # be rescaled into a mask).
    conf = np.full((2, 2), 0.1, np.float32)
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], conf])})
    mask = svc.generate("m.tflite", ["hair"], np.zeros((2, 2, 3), np.uint8),
                        threshold=0.5)
    assert (mask == 0).all()


def test_generate_rejects_unknown_model(tmp_path):
    svc = make_service(tmp_path, {"m.tflite": (["background"], [[0.0]])})
    with pytest.raises(SegmentationError, match="unknown segmentation model"):
        svc.generate("other.tflite", ["background"], np.zeros((2, 2, 3), np.uint8))


def test_generate_rejects_unknown_class(tmp_path):
    svc = make_service(tmp_path, {"m.tflite": (["background", "hair"], [[0.0], [0.0]])})
    with pytest.raises(SegmentationError, match="unknown class.*cats"):
        svc.generate("m.tflite", ["hair", "cats"], np.zeros((2, 2, 3), np.uint8))


def test_generate_rejects_empty_selection(tmp_path):
    svc = make_service(tmp_path, {"m.tflite": (["background"], [[0.0]])})
    with pytest.raises(SegmentationError, match="no classes selected"):
        svc.generate("m.tflite", [], np.zeros((2, 2, 3), np.uint8))


# ---------------- canvas mask write ----------------

def test_canvas_set_mask_replaces():
    c = Canvas()
    c.import_image(_png(np.full((4, 4, 3), 9, np.uint8)))
    c.set_mask(np.full((4, 4), 30, np.uint8))  # some pre-existing mask
    assert (c.mask == 30).all()

    new = np.zeros((4, 4), np.uint8)
    new[1, 1] = 255
    assert c.set_mask(new)  # changed
    assert np.array_equal(c.mask, new)
    # the image was not touched
    assert (c.image == 9).all()


def test_set_mask_requires_image_at_image_size():
    # the mask is per-image: it cannot exist without an image, and must be
    # at the image's size (1:1 with the canvas)
    c = Canvas()
    with pytest.raises(ValueError):
        c.set_mask(np.zeros((3, 3), np.uint8))
    c.import_image(_png(np.full((8, 8, 3), 5, np.uint8)))
    with pytest.raises(ValueError):
        c.set_mask(np.zeros((3, 3), np.uint8))
    # setting the (fresh, empty) mask to the identical zero mask: no change
    assert not c.set_mask(np.zeros((8, 8), np.uint8))
    m = np.zeros((8, 8), np.uint8)
    m[4, 4] = 255
    assert c.set_mask(m)
    assert c.mask.shape == (8, 8)
