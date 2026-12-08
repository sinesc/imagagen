"""Person mask generation via MediaPipe image segmenter models.

Port of the logic of the `a-person-mask-generator` Forge extension: a
MediaPipe *image segmenter* tflite model (e.g.
``selfie_multiclass_256x256.tflite``, whose classes are
background / hair / body-skin / face-skin / clothes / others) runs on the
current canvas image and the per-class *confidence* masks of the selected
classes are unioned (element-wise maximum). The union is then **binarized** at a user
threshold: confidence at or below the threshold produces no mask pixel,
everything above it is fully opaque — a mask with a hard, fully opaque
core. That cut runs on the model's own 256x256 confidence grid and the
resulting iso-contour is rasterized as *polygons* (sub-cell interpolated
marching squares, supersampled fill), so a straight image edge becomes a
straight mask edge instead of a staircase of one-cell steps; the boundary
pixels come out anti-aliased (partial alpha). An optional *feather* radius
Gaussian-blurs that mask, which softens the edge (and only the edge: the
core stays fully opaque) so the inpaint blend gets a smooth transition.
Every ``*.tflite`` file in ``models/segmentation/`` is offered to the UI;
the class names come from the model itself (``ImageSegmenter.labels``),
so any multiclass segmenter works, not just the selfie one. MediaPipe is
imported lazily: nothing torch/mediapipe-related loads at import time or
server start (the mock-backend test suite never touches it).
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Best-effort quieting of *other* native glog/TF C++ log levels (mediapipe
# is imported lazily, so these must be set before first use). They cannot
# reach the TFLite "Created XNNPACK delegate" printf or the glog
# inference_feedback_manager line (see _quiet_stderr), which is why the
# model load itself is wrapped in an fd-2 redirect.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

log = logging.getLogger(__name__)


@contextlib.contextmanager
def _quiet_stderr():
    """Point fd 2 (stderr) at /dev/null for the enclosed block.

    TFLite/MediaPipe's native code writes its ``Created TensorFlow Lite
    XNNPACK delegate`` notice and glog/absl warnings (e.g.
    ``inference_feedback_manager.cc``) straight to the stderr *file
    descriptor*; env vars and Python ``logging``/``warnings`` filters all
    operate above the fd and cannot reach them. Redirecting fd 2 around
    the C model load is the only reliable way to keep that noise out of
    the console. This is process-wide and inherently not thread-safe, but
    segmenter loading runs under ``SegmentationService._lock`` and the
    window is a few milliseconds, so the only output at risk is a stray
    stderr write in that instant.
    """
    sys.stderr.flush()
    saved_fd = os.dup(2)
    with open(os.devnull, "wb") as devnull:
        os.dup2(devnull.fileno(), 2)
        try:
            yield
        finally:
            sys.stderr.flush()
            os.dup2(saved_fd, 2)
    os.close(saved_fd)


# Default cut for the union confidence: the selfie model's per-class
# confidences are not sparse — every class scores ~0.017 (a baseline) on
# every pixel, with boundary pixels up to ~0.6 and solid regions around
# 0.7–0.9. Confidence at or below the cut produces no mask; above it the
# pixel is fully opaque (the UI exposes this as the "Threshold" field).
CONFIDENCE_THRESHOLD = 0.25

# Upper bound for the feather radius in canvas px (mirrors the UI input).
MAX_FEATHER = 64

# Input resolution of the MediaPipe image-segmenter task models (the
# selfie_multiclass_256x256 family). Used to recover the model's own
# confidence grid from the returned field and to undo the mask's half-cell
# placement offset (see _model_grid / _iso_polygons).
MODEL_INPUT_SIZE = 256

# Supersampling factor of the polygon rasterization: the sub-cell contours
# are filled at 4x the output size and box-downsampled, which turns the
# hard polygon outline into a one-pixel anti-aliased mask edge.
RASTER_SUPERSAMPLE = 4


def _model_grid(conf: np.ndarray) -> np.ndarray:
    """Recover the model's own ``MODEL_INPUT_SIZE`` confidence grid.

    MediaPipe resamples its mask grid onto the input image with the grid
    knot ``i`` at output px ``(i + 0.5) * scale`` (measured: the breakpoints
    of the returned field's first difference sit at the centre of every
    output cell, 2048px input / 8px cell), so sampling the field back at
    those positions recovers the grid values exactly (bilinear round-trip
    RMS 0.003 on a synthetic field, 0.009 on a real 1440px photo against a
    field std of 0.33). Sampling anywhere else (a plain resize, say) would
    resample the ramps and smear the edge position by up to half a cell.
    """
    h, w = conf.shape
    n = MODEL_INPUT_SIZE
    gx = np.clip((np.arange(n) + 0.5) * (w / n), 0, w - 1).astype(np.intp)
    gy = np.clip((np.arange(n) + 0.5) * (h / n), 0, h - 1).astype(np.intp)
    return np.ascontiguousarray(conf[np.ix_(gy, gx)], dtype=np.float64)


# Marching squares: case index (bit0 top-left, bit1 top-right, bit2
# bottom-right, bit3 bottom-left corner above the threshold) -> the pairs of
# cell edges the iso-contour crosses. Edges: 0 top (TL-TR), 1 right (TR-BR),
# 2 bottom (BL-BR), 3 left (TL-BL). A case and its complement cross the same
# edges (the iso-line is the same, only the side flips).
_MS_CORNERS = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}
_MS_EDGE_CORNERS = {0: (0, 1), 1: (1, 2), 2: (3, 2), 3: (0, 3)}
_MS_EDGES = {
    1: [(3, 0)], 14: [(3, 0)],
    2: [(0, 1)], 13: [(0, 1)],
    4: [(1, 2)], 11: [(1, 2)],
    8: [(2, 3)], 7: [(2, 3)],
    3: [(3, 1)], 12: [(3, 1)],
    6: [(0, 2)], 9: [(0, 2)],
    # saddles: the centre sample decides which way round they connect
    5: [(3, 0), (1, 2)], 10: [(0, 1), (2, 3)],
}


def _iso_polygons(grid: np.ndarray, threshold: float) -> list[np.ndarray]:
    """Closed sub-cell iso-contours of ``grid`` at ``threshold``.

    Every cell whose corners straddle the threshold gets a segment whose
    endpoints are the *linearly interpolated* crossings on the cell edges
    (not the midpoint snap a naive threshold-then-outline would give), and
    the segments are chained into closed loops through the shared cell
    edges. The grid is zero-padded by one cell so contours that touch the
    image border close off as background outside the frame instead of being
    cut by a straight chord. Returns a list of (N, 2) float arrays of
    ``(x, y)`` in grid units, with confidence sample ``i`` at coordinate
    ``i`` (so the crossing between samples 127 and 128 sits at 127.5).
    Multiplying by the output scale turns those into output px *and* applies
    the half-cell content shift, because sample ``i`` arrives at the image
    at ``(i + 0.5) * scale`` (see :func:`_model_grid`).

    This is what removes the staircase: the thresholded low-resolution grid
    only knows *which* cells are inside, and the interpolated crossings say
    *where within a cell* the edge runs, so a diagonal edge comes out as a
    diagonal instead of a stack of one-cell steps.
    """
    h, w = grid.shape
    pad = np.zeros((h + 2, w + 2), dtype=np.float64)
    pad[1:-1, 1:-1] = grid
    grid = pad
    h, w = grid.shape
    hi = (grid > threshold).astype(np.int8)
    case = (hi[:-1, :-1] + 2 * hi[:-1, 1:] + 4 * hi[1:, 1:] + 8 * hi[1:, :-1])

    def crossing(i: int, j: int, edge: int) -> tuple[float, float]:
        p, q = _MS_EDGE_CORNERS[edge]
        ax, ay = i + _MS_CORNERS[p][0], j + _MS_CORNERS[p][1]
        bx, by = i + _MS_CORNERS[q][0], j + _MS_CORNERS[q][1]
        va, vb = grid[ay, ax], grid[by, bx]
        t = 0.5 if abs(vb - va) < 1e-12 else (threshold - va) / (vb - va)
        return (ax + (bx - ax) * t, ay + (by - ay) * t)

    def key(edge: int, i: int, j: int):
        # canonical id of a cell edge, shared with the neighbouring cell
        if edge == 0:
            return ("h", i, j)          # top = bottom of the cell above
        if edge == 2:
            return ("h", i, j + 1)      # bottom
        if edge == 1:
            return ("v", i + 1, j)      # right = left of the cell rightwards
        return ("v", i, j)              # left

    segments: list[tuple] = []          # (keyA, keyB, ax, ay, bx, by)
    nodes: dict = {}                    # key -> [segment index, ...]
    for j in range(h - 1):
        for i in range(w - 1):
            k = int(case[j, i])
            if k not in _MS_EDGES:
                continue
            pairs = _MS_EDGES[k]
            if k in (5, 10) and 0.25 * (grid[j, i] + grid[j, i + 1]
                                        + grid[j + 1, i] + grid[j + 1, i + 1]) > threshold:
                # centre above the threshold: the two inside corners merge
                pairs = [(3, 2), (0, 1)] if k == 5 else [(3, 0), (1, 2)]
            for ea, eb in pairs:
                pa, pb = crossing(i, j, ea), crossing(i, j, eb)
                ka, kb = key(ea, i, j), key(eb, i, j)
                s = len(segments)
                segments.append((ka, kb, pa[0], pa[1], pb[0], pb[1]))
                nodes.setdefault(ka, []).append(s)
                nodes.setdefault(kb, []).append(s)

    # every node has exactly two incident segments, so the graph is a
    # disjoint union of closed loops: walk each, emitting the entry point
    used = [False] * len(segments)
    loops: list[np.ndarray] = []
    for start in list(nodes):
        while True:
            free = [s for s in nodes[start] if not used[s]]
            if not free:
                break
            s, node = free[0], start
            loop = []
            while True:
                ka, kb, ax, ay, bx, by = segments[s]
                loop.append((ax, ay) if ka == node else (bx, by))
                used[s] = True
                node = kb if ka == node else ka
                if node == start:
                    break
                free = [t for t in nodes.get(node, []) if not used[t]]
                if not free:
                    break               # open contour: drop it
                s = free[0]
            if len(loop) > 2:
                loops.append(np.asarray(loop, dtype=np.float64) - 1.0)
    return loops


def _polygon_area(poly: np.ndarray) -> float:
    """Absolute shoelace area of a polygon in its own units."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _point_in_poly(px: float, py: float, poly: np.ndarray) -> bool:
    """Ray-cast point-in-polygon (crossings to the right of ``px``)."""
    x, y = poly[:, 0], poly[:, 1]
    y2, x2 = np.roll(y, -1), np.roll(x, -1)
    cross = ((y <= py) & (y2 > py)) | ((y2 <= py) & (y > py))
    if not cross.any():
        return False
    t = (py - y[cross]) / (y2[cross] - y[cross])
    return int(np.count_nonzero(x[cross] + t * (x2[cross] - x[cross]) > px)) % 2 == 1


def _inside_point(poly: np.ndarray) -> tuple[float, float]:
    """A point guaranteed to lie inside ``poly`` (for nesting tests).

    The midpoint between the first two crossings of a horizontal line run
    through the polygon's leftmost vertex: the first crossing is that
    vertex's edge, the next one is the far side of the shape, so the
    midpoint between them is inside (a bounding-box centre would not be,
    for crescent-shaped regions).
    """
    x, y = poly[:, 0], poly[:, 1]
    py = float(y[int(np.argmin(x))]) + 1e-6
    y2, x2 = np.roll(y, -1), np.roll(x, -1)
    cross = ((y <= py) & (y2 > py)) | ((y2 <= py) & (y > py))
    if int(np.count_nonzero(cross)) < 2:
        return float(x.mean()), float(y.mean())
    t = (py - y[cross]) / (y2[cross] - y[cross])
    xs = np.sort(x[cross] + t * (x2[cross] - x[cross]))
    return float(0.5 * (xs[0] + xs[1])), py


def _rasterize_polygons(loops: list[np.ndarray], width: int, height: int,
                        scale_x: float, scale_y: float) -> np.ndarray:
    """Fill the iso-contour polygons at ``width`` x ``height`` (uint8 alpha).

    The fill runs at ``RASTER_SUPERSAMPLE`` x the output size and is
    box-downsampled, which anti-aliases the outline. Loops are drawn
    largest-first with alternating fill (inside / hole / inside ...) decided
    by how many other loops contain them, because a plain polygon fill
    would paint every loop solid and close the gaps a shape leaves (e.g.
    between an arm and the torso).
    """
    from PIL import Image, ImageDraw

    ss = RASTER_SUPERSAMPLE
    loops = [lp for lp in loops if _polygon_area(lp) * scale_x * scale_y >= 0.5]
    if not loops:
        return np.zeros((height, width), dtype=np.uint8)
    order = sorted(range(len(loops)), key=lambda i: -_polygon_area(loops[i]))
    refs = {i: _inside_point(loops[i]) for i in order}
    im = Image.new("L", (width * ss, height * ss), 0)
    draw = ImageDraw.Draw(im)
    for i in order:
        px, py = refs[i]
        depth = sum(1 for j in order
                    if j != i and _point_in_poly(px, py, loops[j]))
        pts = [(round(float(x) * scale_x * ss), round(float(y) * scale_y * ss))
               for x, y in loops[i]]
        draw.polygon(pts, fill=0 if depth % 2 else 255)
    if ss > 1:
        im = im.resize((width, height), Image.BOX)
    return np.asarray(im, dtype=np.uint8)


def _correct_grid_offset(conf: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    """Shift a confidence map left/up by half a model-resolution cell.

    Fallback path for images smaller than the model grid (see
    :meth:`SegmentationService.generate`, which uses the exact vectorized
    contour whenever the returned field is at least ``MODEL_INPUT_SIZE``
    across). MediaPipe resamples its model-resolution mask grid onto the input image
    with mismatched pixel conventions, so the returned mask consistently
    sits half a model cell (~W/512, H/512 output px for a 256px model)
    *right and below* the actual image content. Measured on
    dev/references/segmenting/52-women-on-black-background.png (a black-
    background photo whose silhouette is exact ground truth): every
    silhouette edge's confidence midpoint is offset by ~W/512 px right at
    512, 768, 1024, 2048 and 4096 px input widths, and shifting the mask
    back by exactly half a cell maximises IoU against the silhouette.
    (Upstream's a-person-mask-generator has the same behaviour; it just
    never compensates.) The correction runs on the *continuous*
    confidence (before binarizing) so edges land in the right place after
    the threshold cut; out-of-image samples are confidence 0.
    """
    from PIL import Image

    dx = scale_x / 2.0
    dy = scale_y / 2.0
    im = Image.fromarray(np.ascontiguousarray(conf, dtype=np.float32), mode="F")
    # output(x) = conf(x + dx): content moves *left* by dx (and up by dy)
    im = im.transform(im.size, Image.AFFINE, (1.0, 0.0, dx, 0.0, 1.0, dy),
                      resample=Image.BILINEAR)
    return np.asarray(im, dtype=np.float64)


class SegmentationError(Exception):
    """User-facing segmentation failure (no models dir, bad model/class)."""


@dataclass(frozen=True)
class SegmentationModel:
    """One .tflite file in models/segmentation/."""

    id: str  # file name (what the UI sends back)
    name: str  # file stem (display)
    labels: tuple[str, ...]  # the model's class names, in index order


class SegmentationService:
    """Loads segmenter models from ``models/segmentation/`` and masks images.

    Segmenters are created lazily on first use and cached per model. A
    MediaPipe task is not thread-safe, so model loading *and* inference
    are serialized by one lock (segmentation requests come from FastAPI's
    threadpool). ``segmenter_factory`` is injectable for tests; the
    default builds a real MediaPipe ``ImageSegmenter``.
    """

    def __init__(self, models_dir: Path, segmenter_factory=None) -> None:
        self.models_dir = Path(models_dir)
        self._factory = segmenter_factory or self._mediapipe_factory
        self._lock = threading.Lock()
        self._segmenters: dict[str, object] = {}

    # --- segmenter factory / input image (overridable in tests) ---
    @staticmethod
    def _mediapipe_factory(path: Path) -> object:
        import mediapipe as mp

        # Attribute access on purpose: `mediapipe.tasks` is an alias of
        # the `mediapipe.tasks.python` package (mediapipe 1.x), so
        # `import mediapipe.tasks.vision` fails but `mp.tasks.vision` works.
        vision = mp.tasks.vision
        options = vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            output_category_mask=True,
        )
        # The native load writes to the stderr fd directly; hide it.
        with _quiet_stderr():
            return vision.ImageSegmenter.create_from_options(options)

    def _make_image(self, rgb: np.ndarray) -> object:
        """Wrap an HxWx3 uint8 numpy array as the segmenter's input image."""
        import mediapipe as mp

        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # --- public API ---
    def segmenter(self, model_id: str) -> object:
        """The (cached) loaded segmenter for ``models_dir/model_id``."""
        with self._lock:
            seg = self._segmenters.get(model_id)
            if seg is None:
                path = self.models_dir / model_id
                if not path.is_file():
                    raise SegmentationError(
                        f"unknown segmentation model: {model_id} "
                        f"(files in models/segmentation/)")
                try:
                    seg = self._factory(path)
                except Exception as e:
                    raise SegmentationError(
                        f"cannot load segmentation model {model_id}: {e}") from e
                self._segmenters[model_id] = seg
            return seg

    def list_models(self) -> list[SegmentationModel]:
        """Every readable .tflite in the models dir (case-insensitive name
        order), with its class labels.

        A file that fails to load is skipped (logged) so one bad model
        does not take the whole dropdown down.
        """
        if not self.models_dir.is_dir():
            return []
        out: list[SegmentationModel] = []
        for p in sorted(self.models_dir.iterdir(), key=lambda x: x.name.lower()):
            if p.suffix.lower() != ".tflite" or not p.is_file():
                continue
            try:
                seg = self.segmenter(p.name)
            except SegmentationError as e:
                log.warning("segmentation: skipping %s: %s", p.name, e)
                continue
            out.append(
                SegmentationModel(id=p.name, name=p.stem, labels=tuple(seg.labels)))
        return out

    def close(self) -> None:
        """Close all cached segmenters (server shutdown)."""
        with self._lock:
            for seg in self._segmenters.values():
                try:
                    seg.close()
                except Exception:  # noqa: S112 - shutdown only
                    pass
            self._segmenters.clear()

    def generate(
        self,
        model_id: str,
        classes: list[str],
        rgb: np.ndarray,
        threshold: float = CONFIDENCE_THRESHOLD,
        feather: float = 0.0,
    ) -> np.ndarray:
        """Segment ``rgb`` (HxWx3 uint8) and return the union mask of the
        selected classes as HxW uint8 alpha.

        The union is cut at ``threshold`` (a confidence in 0..1): at or
        below it a pixel stays transparent, above it it is fully opaque.
        The models' confidences are not calibrated to 1.0 (a solid region
        tops out around 0.7–0.9), which is why the binarized mask is fully
        opaque instead of carrying the confidence as alpha. ``feather``
        (canvas px, 0 = off) Gaussian-blurs the resulting binary mask,
        softening only its edge.

        Images at least ``MODEL_INPUT_SIZE`` across take the vectorized
        path (the model grid's iso-contour, rasterized as anti-aliased
        polygons); smaller ones fall back to thresholding the resampled
        field, where a model cell is no bigger than an output pixel.

        Raises :class:`SegmentationError` for unknown models, unknown
        classes, an empty selection, or an out-of-range threshold/feather.
        """
        if not classes:
            raise SegmentationError("no classes selected")
        if not 0.0 <= threshold <= 1.0:
            raise SegmentationError(
                f"threshold must be between 0.0 and 1.0 (got {threshold})")
        if not 0.0 <= feather <= MAX_FEATHER:
            raise SegmentationError(
                f"feather must be between 0 and {MAX_FEATHER} px "
                f"(got {feather})")
        seg = self.segmenter(model_id)
        labels = list(seg.labels)
        missing = sorted({c for c in classes if c not in labels})
        if missing:
            raise SegmentationError(
                f"unknown class(es) for {model_id}: {', '.join(missing)}")
        rgb = np.ascontiguousarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise SegmentationError("input image must be HxWx3")
        with self._lock:
            out = seg.segment(self._make_image(rgb))
            # confidence masks come back as (H, W, 1); flatten to (H, W)
            confs = []
            for m in out.confidence_masks:
                a = np.asarray(m.numpy_view(), dtype=np.float32)
                if a.size == rgb.size // 3:
                    a = a.reshape(rgb.shape[:2])
                confs.append(a)
        # Union: element-wise maximum of the selected classes' confidences
        # (dedup preserves the user's order; order does not matter for max)
        mask = None
        for name in dict.fromkeys(classes):
            a = np.clip(confs[labels.index(name)], 0.0, 1.0)
            mask = a if mask is None else np.maximum(mask, a)
        assert mask is not None
        # Cut at the threshold and binarize: the confidence is NOT kept as
        # the alpha (a solid region only reaches ~0.7-0.9, which would
        # render the core semi-transparent), so above the cut a pixel is
        # fully opaque. The cut runs on the raw confidence on purpose: a
        # per-run peak-normalization would make the threshold relative and
        # turn an all-noise run (a class that is not in the image at all)
        # into a fully masked canvas.
        # Both paths undo MediaPipe's half-cell right/down mask offset on
        # the continuous confidence, i.e. before the threshold cut, so the
        # binarized edge tracks the true image edge instead of sitting half
        # a model cell to its right.
        scale_x = rgb.shape[1] / MODEL_INPUT_SIZE
        scale_y = rgb.shape[0] / MODEL_INPUT_SIZE
        if mask.shape == rgb.shape[:2] and min(mask.shape) >= MODEL_INPUT_SIZE:
            # Vectorized path: cut the model's own confidence grid and
            # rasterize the resulting sub-cell contours as polygons. The
            # half-cell compensation is exact here: grid knot i sits at
            # output px (i + 0.5) * scale, and shifting the content left/up
            # by half a cell maps it to i * scale, which is the scale the
            # contour coordinates are multiplied by.
            grid = _model_grid(mask)
            loops = _iso_polygons(grid, threshold)
            mask = _rasterize_polygons(loops, rgb.shape[1], rgb.shape[0],
                                       scale_x, scale_y).astype(np.float64)
        else:
            mask = _correct_grid_offset(mask, scale_x, scale_y)
            mask = np.where(mask > threshold, 255.0, 0.0)
        if feather > 0.0:
            # Blur the binary mask: the edge softens, the opaque core
            # (interior) stays fully opaque.
            from PIL import Image, ImageFilter

            im = Image.fromarray(mask.astype(np.uint8), mode="L")
            im = im.filter(ImageFilter.GaussianBlur(radius=feather))
            mask = np.asarray(im, dtype=np.float64)
        return mask.astype(np.uint8)
