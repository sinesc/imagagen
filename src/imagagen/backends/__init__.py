"""Model backend interface.

The rest of imagagen (queue, generation, API) talks to this interface only,
so the CPU MockBackend can stand in for a real SDXL backend in tests and in
environments without a GPU.
"""

from __future__ import annotations

import hashlib
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..sag import SelfAttentionGuidance
from ..soft_inpaint import SoftInpainting

if TYPE_CHECKING:  # torch stays a lazy import in this module (see device_tensor)
    import torch

# Serializes every operation that CREATES torch parameters across ALL
# backends (one per GPU, each on its own worker thread): model init
# (SdxlBackend.__init__ / from_single_file) and LoRA apply/unload
# (_apply_loras: peft adapters in SDXL, registered delta parameters in
# Flux). They go through peft/transformers, whose ``_init_on_device``
# context manager MONKEY-PATCHES GLOBAL torch state
# (``nn.Module.register_parameter``, ``torch.empty``/``zeros``/...);
# that patch is not thread-safe. Two threads creating parameters
# concurrently interleave the global patches, and a parameter
# registration runs through the wrong thread's ``register_empty_parameter``,
# which copies ``param.__dict__`` (including transformers'
# ``_is_hf_initialized`` flag) into ``Parameter.__new__`` kwargs ->
# ``TypeError: Parameter.__new__() got an unexpected keyword argument
# "_is_hf_initialized"``. Holding this lock makes parameter creation
# single-threaded process-wide. (It is always acquired innermost -- after
# state.lock / self._lock -- so no deadlock.)
_PARAM_INIT_LOCK = threading.RLock()

#: built-in CFG when neither the user (sentinel -1) nor the model
#: configuration provide an override (A1111's universal default)
DEFAULT_CFG = 7.0

#: the "model default" step count built-in (families override via
#: :meth:`ModelBackend.resolve_defaults`)
DEFAULT_STEPS = 20


def model_hash(path) -> str:
    """md5[:16] of the first 100 MB of the checkpoint (the PNG "Model
    hash"). Shared by all real backends (they set ``model_hash`` at load)
    and by /api/save-params (which records it WITHOUT loading the model)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            if f.tell() >= 100 * 2**20:
                break
    return h.hexdigest()[:16]

#: default LRU cap for a model's prompt-encoding cache
_ENC_CACHE_MAX = 8

#: how many models keep prompt-encoding caches at once (per-model LRU)
_MAX_CACHED_MODELS = 8


class EncCache(OrderedDict):
    """LRU store of CPU-side encoded prompt tensors for one model.

    Shared across that model's per-GPU backend instances (each holds a
    reference to the same object): an encoding is a deterministic function
    of the encoder weights and the prompt, so every instance of the model
    on every GPU can reuse it. The generation queue pre-encodes a wildcard
    batch in one encoder session on the primary GPU, and every task of the
    batch is then a cache hit wherever it runs.

    ``max`` is the LRU cap; ``bump`` grows it (a pre-encoded batch must not
    be evicted before all of its tasks have run).
    """

    def __init__(self, max_entries: int = _ENC_CACHE_MAX) -> None:
        super().__init__()
        self.max = max_entries

    def bump(self, entries: int) -> None:
        if entries > self.max:
            self.max = entries


_shared_enc_caches: OrderedDict[tuple[str, str], EncCache] = OrderedDict()


def shared_enc_cache(family: str, model_id: str) -> EncCache:
    """The shared prompt-encoding cache for one (family, model_id)."""
    key = (family, model_id)
    cache = _shared_enc_caches.get(key)
    if cache is None:
        _shared_enc_caches[key] = cache = EncCache()
    _shared_enc_caches.move_to_end(key)
    while len(_shared_enc_caches) > _MAX_CACHED_MODELS:
        _shared_enc_caches.popitem(last=False)
    return cache


class GenerateRequest(BaseModel):
    # init_image/init_mask are numpy arrays passed in-process (never from JSON);
    # JSON callers leave them as None.
    model_config = ConfigDict(arbitrary_types_allowed=True)
    prompt: str
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    steps: int = 20  # <= 0 = "model default": the backend resolves its built-in
    cfg: float = DEFAULT_CFG  # <= 0 = "model default": the backend resolves its built-in
    seed: int = -1  # -1 => random; batch callers pass explicit seeds
    sampler: str | None = None  # None => backend default
    scheduler: str | None = None
    model_id: str = ""
    model_name: str = ""
    loras: list[tuple[str, float]] = Field(default_factory=list)
    # Flux: the CFG value is the embedded guidance (distilled, one pass per
    # step, negative prompt ignored) when True; classic CFG with the
    # negative prompt (two passes per step) when False. Inert for SDXL.
    distilled: bool = True
    # Krea 2: True selects the turbo checkpoint class (8 steps, no CFG,
    # mu pinned to 1.15) over the raw class (12 steps, standard CFG 1.5,
    # resolution-derived mu). Set from the model config entry, never from
    # JSON. Inert for every other family.
    turbo: bool = False
    # inpainting
    init_image: np.ndarray | None = None  # HxWx3 uint8
    init_mask: np.ndarray | None = None  # HxW uint8, 0..255 (255 = inpaint here)
    # reference image: an image that informs the generation (it is NOT the
    # img2img base). Passed in-process exactly like init_image (the queue
    # resolves the UI's reference_image_id through the canvas store);
    # JSON callers leave it None. Backends condition on it (phase 1:
    # a VLM caption appended to the positive prompt).
    reference_image: np.ndarray | None = None  # HxWx3 uint8
    # which caption sections to fold into the prompt (None = all;
    # [] = apply nothing; see imagagen.reference.parse_caption_sections
    # and the UI tag row under the negative prompt).
    reference_sections: list[str] | None = None
    # preview-only flag (POST /api/reference/caption): the backend runs
    # ONLY the reference captioning and returns the caption in
    # GenerateResult.reference_caption (no image, no sampling). Never set
    # by a generation request.
    caption_only: bool = False
    denoise: float = 0.75
    # soft inpainting (Forge builtin extension): per-step latent blend
    # replacing the hard content lock + difference-based pixel composite
    # (inpaint modes only; ignored by backends that do not support it)
    soft_inpainting: SoftInpainting | None = None
    # self attention guidance (Forge builtin extension): an extra
    # unconditional pass sharpens the regions the model's self-attention
    # focuses on (all modes; requires cfg > 1, ignored by backends that
    # do not support it)
    sag: SelfAttentionGuidance | None = None

    def resolved_seed(self) -> int:
        import random

        return random.randrange(2**31) if self.seed == -1 else self.seed


@dataclass
class GenerateResult:
    image: np.ndarray  # HxWx3 uint8
    seed: int
    # The effective parameters the backend actually used (they differ from
    # the request only when it carried the "model default" sentinel, steps/
    # cfg <= 0); the PNG metadata records these, never the raw request
    # values.
    steps: int | None = None
    cfg: float | None = None
    # Flux only: the effective distilled/classic-CFG mode (None = the
    # backend is not Flux). A schnell-class checkpoint silently demotes a
    # distilled request to classic CFG, so this is not necessarily the
    # request's flag.
    distilled: bool | None = None
    # Krea 2 only: the effective raw/turbo checkpoint class (None = the
    # backend is not Krea 2).
    turbo: bool | None = None
    # The reference-image caption the backend applied (None = no reference
    # was used). Recorded in the PNG metadata ("Reference:" line); the
    # caption_only preview path returns ONLY this (image is a zero-size
    # array).
    reference_caption: str | None = None
    # The caption section titles actually applied (None = no reference
    # was used). Recorded in the PNG metadata.
    reference_sections: list[str] | None = None


ProgressCallback = Callable[[float, str], None]  # fraction 0..1, message

# Phase messages a backend reports through the progress callback to mark the
# start of a generation stage. They are not step progress: the queue renders
# them as user-facing status text ("Encoding prompt…", "Inpainting @
# 1024x1280…") and they carry no fraction, so the fraction passed with them
# is ignored (the bar keeps its current value).
PHASE_ENCODING = "phase:encoding"
PHASE_DENOISING = "phase:denoising"
#: the reference-image captioning runs (VLM describing the reference)
PHASE_REFERENCE = "phase:reference"
#: the captioner's towers are built for the first time (multi-second
#: safetensors load; reported only then -- a warm captioner is silent)
PHASE_REFERENCE_LOADING = "phase:reference_loading"
#: the caption is complete (marks the end of the preview/caption span)
PHASE_REFERENCE_DONE = "phase:reference_done"

#: User-facing status text for the phase markers (the toolbar status line).
#: Every text starts with a capital letter, and a text that reports an
#: action still running ends on an ellipsis; only PHASE_REFERENCE_DONE
#: reports a finished step. PHASE_DENOISING is not listed: its text is the
#: job's mode verb plus the size the model generates at, which only the
#: queue knows (queue._mode_word + the request's W x H).
PHASE_TEXT = {
    PHASE_ENCODING: "Encoding prompt…",
    PHASE_REFERENCE: "Describing reference image…",
    PHASE_REFERENCE_LOADING: "Loading captioning model…",
    PHASE_REFERENCE_DONE: "Reference caption ready",
}

#: MockBackend's caption: carries the section structure real VLM
#: captions have (unlabeled preamble, **Title:** block, trailing
#: summary) so the UI section-tag row is exercised without a GPU.
MOCK_REFERENCE_CAPTION = (
    "This is a mock reference caption.\n\n"
    "**Subject:**\nA mock subject paragraph.\n\n"
    "In summary, a mock summary."
)


def report_phase(progress: ProgressCallback | None, phase: str) -> None:
    """Report the start of a generation phase (no-op without a callback).

    Backends call this right before the text encoder runs -- on a cache miss
    only: a hit is instantaneous and would just flash the label -- and right
    before the sampling loop.
    """
    if progress is not None:
        progress(0.0, phase)


def format_loras(loras: list[tuple[str, float]] | tuple[tuple[str, float], ...]) -> str:
    """`name (weight), ...` for log messages; `-` when empty."""
    if not loras:
        return "-"
    return ", ".join(f"{name} ({weight:g})" for name, weight in loras)


def device_tensor(arr: np.ndarray, device) -> torch.Tensor:
    """Image/mask numpy array -> torch tensor on *device* (own copy).

    Every backend uses this for the img2img/inpaint init image and mask
    instead of ``torch.from_numpy(np.ascontiguousarray(arr))``, which warns
    "The given NumPy array is not writable": Pillow >= 12 exports its pixel
    buffer READ-ONLY, so anything built by ``np.asarray(Image...)``
    (generation.resize_image / rotate_canvas / crop-then-resize, i.e. every
    init image and mask that reaches a backend) is read-only, and
    ``np.ascontiguousarray`` returns that SAME read-only object when the
    input is already C-contiguous. ``np.array(..., copy=True)`` forces a
    writable C-contiguous copy, so the tensor owns writable memory and the
    warning (and the shared-read-only-memory hazard) is gone.
    """
    import torch

    return torch.from_numpy(np.array(arr, copy=True, order="C")).to(device)


class ModelBackend(ABC):
    """A loadable, generatable model (e.g. one SDXL checkpoint)."""

    #: unique id, e.g. the relative path "test-dir/JuggernautXL9.0"
    model_id: str
    #: display name in the UI
    name: str
    #: backend built-in sampler/scheduler names (used when request leaves them None)
    default_sampler: str = "Euler a"
    default_scheduler: str = "Karras"
    #: md5[:16] of the first 100MB of the checkpoint ("" for mocks)
    model_hash: str = ""
    #: the checkpoint family (the ``models/<family>/`` dir the checkpoint
    #: lives in; recorded as ``model_family`` in the PNG metadata so an
    #: import of a moved/renamed checkpoint can still pick the family)
    family: str | None = None
    #: whether attached LoRAs are actually applied to the weights (False:
    #: they are ignored and kept out of the PNG metadata)
    supports_loras: bool = True
    #: the model is a Flux (the "Distilled:" PNG metadata line applies)
    is_flux: bool = False
    #: the model is a Z-Image (single-pass: no CFG, effective cfg 1.0)
    is_zimage: bool = False
    #: the model is a Krea 2 (the raw/turbo checkpoint-class flag applies)
    is_krea2: bool = False
    #: whether the model can be moved out of VRAM (to RAM) after use
    #: (False: unload is a no-op and the model stays resident)
    can_park: bool = False

    @classmethod
    def resolve_defaults(
        cls,
        distilled: bool = False,
        turbo: bool = False,
        supports_distilled: bool = True,
    ) -> tuple[int, float]:
        """The built-in ``(steps, cfg)`` the "model default" sentinel
        (request.steps/cfg <= 0) resolves to. THE single source of truth:
        the backends' sampling code calls this, and /api/save-params uses
        it to record concrete values for a UI-settings snapshot without
        loading the model. ``distilled``/``supports_distilled`` are Flux
        only (the cfg value is the guidance in distilled mode, the classic
        CFG otherwise; a schnell-class checkpoint lacks the guidance
        embedding), ``turbo`` is Krea 2 only."""
        return DEFAULT_STEPS, DEFAULT_CFG

    @abstractmethod
    def generate(
        self, request: GenerateRequest, progress: ProgressCallback | None = None
    ) -> GenerateResult:
        """Run a single generation. `progress` may be called at will.

        Report the start of each stage with :func:`report_phase`:
        :data:`PHASE_ENCODING` right before an actual text-encoder run (a
        cache hit is instantaneous, so it is skipped there) and
        :data:`PHASE_DENOISING` right before the sampling loop. The queue
        turns them into the UI's status texts ("Encoding prompt…",
        "Inpainting @ 1024x1280…"); per-step progress goes through the same
        callback as `"step <done>/<total>"`.
        """

    @abstractmethod
    def cancel(self) -> None:
        """Request cancellation of the in-flight generation (checked per step)."""

    def unload(self) -> None:  # noqa: B027  # optional hook, default no-op is meaningful
        """Move the model out of VRAM into RAM (inverse of :meth:`load`).

        The default does nothing: model types that cannot be moved simply
        stay in VRAM.
        """

    def pre_encode(self, pairs: list[tuple[str, str]],  # noqa: B027  # optional hook
                   reserve: int | None = None) -> None:
        """Encode every ``(prompt, negative_prompt)`` pair into the shared
        prompt-encoding cache (see :func:`shared_enc_cache`), ideally in a
        single text-encoder session.

        The generation queue calls this for wildcard batches BEFORE any of
        their tasks runs: without it every task of the batch carries a
        different resolved prompt, misses the cache, and re-loads / swaps
        the (multi-GiB) text encoder for itself. After this call every task
        of the batch is a cache hit and the encoder crosses the bus once
        per batch, not once per image. The default is a no-op (mock).
        """

    def encoding_cached(self, prompt: str, negative: str) -> bool:
        """True when a generation with this (positive, negative) prompt
        would HIT the shared prompt-encoding cache, i.e. the text encoders
        would not have to run for it. The default is True (types without a
        text-encoder swap have nothing to prefetch).

        :meth:`imagagen.models.ModelRegistry.prefetch_text_encoder` skips
        the prompt-change prefetch when this returns True.
        """
        return True

    def prepare_text_encode(self) -> None:  # noqa: B027  # optional hook
        """Move this backend's VRAM into its "about to encode" layout: text
        encoders on ``te_device``, transformer parked on the CPU **only**
        when the two cannot co-reside (the same fit check an actual encode
        performs). Called on a prompt change whose encoding would miss the
        cache (imagagen.ini prefetch-text-encoder), so the expensive bus
        swap happens while the user still types instead of at generation
        start; the next generation encodes on the resident encoder.

        Must leave the backend generation-ready: the encode path
        (``_encode_pairs`` and the cache-hit paths) restores a
        CPU-parked transformer before sampling. The default is a no-op
        (mock and families without a swap).
        """

    def load(self) -> None:  # noqa: B027  # optional hook, default no-op is meaningful
        """Move a previously parked model back to its GPU (inverse of
        :meth:`unload`). The default does nothing for non-parkable types."""


class MockBackend(ModelBackend):
    """Deterministic, CPU-only backend for tests and GPU-less development.

    Produces a seeded gradient + noise image so inpaint/resize/mask logic can
    be verified without any model weights.
    """

    def __init__(self, model_id: str = "mock/mock.safetensors", steps_delay: float = 0.0):
        self.model_id = model_id
        self.name = "Mock Model"
        self.family = "sdxl"  # mirrors _MockRegistry (the mock is an SDXL stand-in)
        self._cancelled = None
        self._steps_delay = steps_delay

    def cancel(self) -> None:
        self._cancelled = object()

    def generate(
        self, request: GenerateRequest, progress: ProgressCallback | None = None
    ) -> GenerateResult:
        import time

        seed = request.resolved_seed()
        self._cancelled = None
        # reference caption preview: echo the mock caption without any
        # image work (mirrors the real backends' caption_only path).
        # The mock caption carries the section structure real captions
        # have (Overview + **Subject:** + Summary) so the UI tag row is
        # exercised by the UI/integration tests.
        caption = MOCK_REFERENCE_CAPTION if request.reference_image \
            is not None else None
        from ..reference import selected_caption_titles
        applied = selected_caption_titles(caption, request.reference_sections) \
            if caption is not None else None
        if request.caption_only:
            return GenerateResult(
                image=np.zeros((0, 0, 3), dtype=np.uint8), seed=seed,
                reference_caption=caption)
        report_phase(progress, PHASE_ENCODING)
        # the "model default" sentinel (steps/cfg <= 0) resolves to the
        # built-in values, as the real backends do (the PNG metadata
        # records the effective values the backend used)
        d_steps, d_cfg = self.resolve_defaults()
        steps = request.steps if request.steps > 0 else d_steps
        cfg = request.cfg if request.cfg > 0 else d_cfg
        rng = np.random.default_rng(seed)
        h, w = request.height, request.width
        yy, xx = np.mgrid[0:h, 0:w]
        img = np.dstack(
            [
                (xx / max(w - 1, 1)) * 255,  # horizontal ramp, encodes width
                (yy / max(h - 1, 1)) * 255,  # vertical ramp, encodes height
                np.full((h, w), (seed % 251) * 255 // 250),  # encodes seed
            ]
        ).astype(np.float32)
        img += rng.standard_normal((h, w, 3)) * 12  # small noise, encodes seed
        if request.init_image is not None:
            # blend toward the init image where there is no mask
            if request.init_mask is not None:
                mask = request.init_mask.astype(np.float32) / 255.0
            else:
                mask = 0.0
            mask = mask[..., None] * request.denoise
            img = img * mask + request.init_image.astype(np.float32) * (1.0 - mask)
        report_phase(progress, PHASE_DENOISING)
        for i in range(max(1, steps)):
            if self._cancelled is not None:
                raise InterruptedError("generation cancelled")
            if self._steps_delay:
                time.sleep(self._steps_delay)
            if progress:
                progress((i + 1) / steps, f"step {i + 1}/{steps}")
        return GenerateResult(
            image=np.clip(img, 0, 255).astype(np.uint8), seed=seed,
            steps=steps, cfg=cfg, reference_caption=caption,
            reference_sections=applied)
