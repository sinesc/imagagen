"""CLI tool: print an image file's generation metadata as imagagen-format JSON.

Reads the generation settings embedded in an image (our own JSON
`parameters` chunk, the legacy A1111/Forge text `parameters` chunk, JPEG
comments carrying the same, or standalone text chunks) and prints them as
the imagagen JSON document.

A1111/Forge metadata is **normalized to exactly the shape imagagen itself
writes** -- i.e. the metadata an imagagen re-save of the imported image
would carry:

* LoRA tokens baked into the prompt text become `loras` `name@weight`
  entries, resolved to this install's LoRA files (subfolder names, Forge
  `Lora hashes`); the `lora_hashes` key is dropped afterwards (it is not a
  key imagagen writes),
* applied styles are peeled out of the expanded prompt into a `styles`
  list via the styles store,
* Forge's `Schedule type` becomes our `scheduler` key (A1111-style fused
  sampler strings like "DPM++ 2M Karras" are split),
* the checkpoint is resolved against this install's model registry:
  `model` becomes the imagagen model id, `model_hash` the imagagen hash,
  and `model_config`/`model_family` are filled in (when the checkpoint is
  not in this install the recorded values are kept),
* `version` is the imagagen version that writes the document (the
  generating Forge version is reported on stderr),
* keys imagagen does not write (Forge `Hires ...`, `VAE`, ...) are
  dropped (`--extras` keeps them),
* our own images are already normalized and pass through verbatim.

Accepts an image file OR a directory: with a directory, every contained
image (recursive) is processed and printed as one streaming line per file
(``"<filename>": <meta>,``), flushed immediately so interrupting the run
still yields everything read so far.

Usage: python -m imagagen.pngmeta IMAGE|DIR [--styles PATH] [--no-styles]
       [--no-install] [--extras] [--raw]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from . import metadata
from .config import load_config
from .styles import StyleStore

# project root: src/imagagen/pngmeta.py -> parents[2]
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# canonical key order of our format; keys imagagen does not write follow
# in insertion order only with --extras (lenient: Forge extras travel along)
_KEY_ORDER = [
    "format",
    "version",
    "prompt",
    "negative_prompt",
    "steps",
    "sampler",
    "scheduler",
    "cfg",
    "seed",
    "width",
    "height",
    "model",
    "model_hash",
    "model_config",
    "model_family",
    "denoise",
    "rotation",
    "loras",
    "disabled_loras",
    "styles",
    "Soft inpainting enabled",
    "Soft inpainting schedule bias",
    "Soft inpainting preservation strength",
    "Soft inpainting transition contrast boost",
    "Soft inpainting mask influence",
    "Soft inpainting difference threshold",
    "Soft inpainting difference contrast",
    "Distilled",
    "Turbo",
    "reference_caption",
    "reference_sections",
    "activation_tags",
    "outpaint_placement",
    "sag_enabled",
    "sag_scale",
    "sag_blur_sigma",
    "sag_threshold",
]

# everything metadata.build_parameters can write: with normalization (the
# default) the output is filtered down to exactly these keys
_CANONICAL_KEYS = frozenset(_KEY_ORDER)

# imagagen scheduler names plus the A1111/Forge ones, for case-Canonical
# ("karras" -> "Karras") and for splitting fused A1111 sampler strings
# ("DPM++ 2M Karras" -> sampler "DPM++ 2M" + scheduler "Karras")
_SCHEDULERS = [
    "Karras",
    "Exponential",
    "Polyexponential",
    "Normal",
    "Simple",
    "SGM Standard",
    "Orchestrated",
    "Balanced",
    "LAGUM",
]
_SCHED_CANONICAL = {s.lower(): s for s in _SCHEDULERS}


def _model_hash(path: Path) -> str:
    """md5[:16] of the first 100 MB of the checkpoint (the imagagen PNG
    "model_hash"; same recipe the backends use, inlined to keep this tool
    free of the torch-import chain)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
            if f.tell() >= 100 * 2**20:
                break
    return h.hexdigest()[:16]


class Install:
    """This imagagen install's model registry + configuration store.

    A lightweight stand-in for the server's :class:`ModelRegistry` (no
    GPU/backends involved): the checkpoint discovery mirrors the registry's
    ``models/<family>/`` layout so :func:`model_configs.match_entry` and
    :func:`models.resolve_lora_names` work exactly like on PNG import.
    """

    def __init__(self, config) -> None:
        from .model_configs import ConfigStore
        from .models import _walk_files, name_sort_key

        self.config = config
        self.models: list[dict[str, Any]] = []
        families = ("sdxl", "flux", "zimage", "krea2")
        suffixes = {
            "flux": (".gguf", ".safetensors"),
            "sdxl": (".safetensors", ".ckpt"),
            "zimage": (".safetensors",),
            "krea2": (".safetensors",),
        }
        for family in families:
            fam_dir = config.models_dir / family
            if not fam_dir.is_dir():
                continue
            for f in sorted(_walk_files(fam_dir, suffixes[family]),
                            key=name_sort_key):
                rel = f.relative_to(fam_dir).with_suffix("").as_posix()
                self.models.append({"id": rel, "name": rel, "family": family,
                                    "path": f})
        self.store = ConfigStore(
            config, lambda: [{"id": m["id"], "name": m["name"],
                              "family": m["family"]} for m in self.models]
        )

    def path_for(self, model_id: str) -> Path | None:
        for m in self.models:
            if m["id"] == model_id:
                return m["path"]
        return None

    def family_for(self, model_id: str) -> str | None:
        for m in self.models:
            if m["id"] == model_id:
                return m["family"]
        return None


def normalize_legacy_keys(doc: dict[str, Any]) -> None:
    """In-place: map A1111/Forge key spellings onto our keys."""
    # Forge records the scheduler as "Schedule type" (our key is
    # "scheduler"); canonicalize the casing ("karras" -> "Karras")
    st = doc.pop("Schedule type", None)
    if "scheduler" not in doc and st:
        doc["scheduler"] = str(st).strip()
    if "scheduler" in doc:
        # canonical casing for all sources ("karras" -> "Karras")
        s = str(doc["scheduler"]).strip()
        doc["scheduler"] = _SCHED_CANONICAL.get(s.lower(), s)
    # old A1111 fuses the scheduler into the sampler name ("DPM++ 2M Karras")
    sampler = doc.get("sampler")
    if sampler and "scheduler" not in doc:
        head, _, tail = str(sampler).rpartition(" ")
        canon = _SCHED_CANONICAL.get(tail.strip().lower())
        if head.strip() and canon:
            doc["sampler"] = head.strip()
            doc["scheduler"] = canon


def convert_to_imagagen(
    meta: dict[str, Any],
    width: int,
    height: int,
    style_store: StyleStore | None = None,
    install: Install | None = None,
) -> dict[str, Any]:
    """Normalize a parsed metadata dict to the imagagen JSON format.

    Our own images are already in the format (the parsed JSON document is
    returned verbatim). A1111/Forge dicts are converted to the exact shape
    an imagagen re-save of the imported image would carry:

    * ``<lora:NAME:WEIGHT>`` tokens are extracted from the prompt into
      ``loras`` ``name@weight`` entries (Forge bakes them into the prompt)
      and, with ``install``, resolved to the on-disk LoRA names (subfolder
      prefixes, Forge ``Lora hashes``) like the UI import does,
    * applied styles are peeled out of the (expanded) prompt into the
      ``styles`` list via the style store, when one is given,
    * Forge's ``Schedule type`` / fused A1111 sampler strings become our
      ``scheduler`` key,
    * with ``install``, the checkpoint is resolved against this install:
      ``model`` = imagagen model id, ``model_hash`` = imagagen hash,
      ``model_config`` = selected configuration name, ``model_family`` =
      checkpoint family (an unresolvable checkpoint keeps the recorded
      model + hash),
    * ``version`` becomes the imagagen version writing this document,
    * ``width``/``height`` are filled from the image when absent,
    * the ``format`` key marks the result as our format.
    """
    doc = dict(meta)
    if doc.get("format") == metadata._FORMAT:
        return doc
    prompt = doc.get("prompt", "")
    negative = doc.get("negative_prompt", "")
    loras, base_prompt = metadata.extract_prompt_loras(prompt)
    if loras:
        doc.setdefault("loras", []).extend(f"{n}@{w:g}" for n, w in loras)
    doc["prompt"] = base_prompt
    if style_store is not None:
        found, base_prompt, base_negative = style_store.extract_styles(
            base_prompt, negative
        )
        doc["prompt"] = base_prompt
        if found:
            doc["styles"] = [s.to_dict() for s in found]
            if "negative_prompt" in doc:
                doc["negative_prompt"] = base_negative
    normalize_legacy_keys(doc)
    doc.setdefault("width", width)
    doc.setdefault("height", height)
    # the document is now written by imagagen: version = our version
    # (the generating Forge/A1111 version is not a key we store; the
    # caller reports it on stderr)
    doc["version"] = metadata._VERSION
    doc["format"] = metadata._FORMAT
    if install is not None:
        _resolve_against_install(doc, install)
    # canonical key order first, remaining (Forge) keys verbatim after
    ordered = {k: doc[k] for k in _KEY_ORDER if k in doc}
    ordered.update(doc)
    return ordered


def _resolve_against_install(doc: dict[str, Any], install: Install) -> None:
    """Resolve LoRAs + checkpoint against this install (PNG-import logic)."""
    from .model_configs import match_entry
    from .models import resolve_lora_names

    pairs = metadata.parse_lora_entries(doc.get("loras"))
    if pairs:
        resolved = resolve_lora_names(
            [n for n, _ in pairs], install.config, doc.get("lora_hashes")
        )
        doc["loras"] = [f"{n}@{w:g}"
                        for n, (_, w) in zip(resolved, pairs, strict=True)]
    # "Lora hashes" is a Forge key: after resolving, the loras entries
    # carry the definitive names and the hashes serve no further purpose
    doc.pop("lora_hashes", None)
    hit = match_entry(
        install.store.entries(),
        model=doc.get("model"),
        loras=pairs,
    )
    if hit is None:
        return  # checkpoint not in this install: keep recorded model + hash
    doc["model"] = hit.model_id
    doc["model_config"] = hit.name
    fam = install.family_for(hit.model_id)
    if fam:
        doc["model_family"] = fam
    path = install.path_for(hit.model_id)
    if path is not None:
        doc["model_hash"] = _model_hash(path)


def read_image_metadata(path: Path) -> tuple[dict[str, Any] | None, int, int]:
    """(meta, width, height) from an image file; meta is None if it has none.

    PNG/WebP text chunks go through :func:`imagagen.metadata.read_metadata`;
    JPEG (where A1111/Forge store the parameters text in the JPEG comment)
    gets an extra fallback.
    """
    data = path.read_bytes()
    meta = metadata.read_metadata(data)
    img = Image.open(path)
    width, height = img.size
    if meta is not None:
        return meta, width, height
    comment = (img.info or {}).get("comment")
    if comment:
        text = comment.decode("utf-8", "replace") if isinstance(comment, bytes) else str(comment)
        # A1111/Forge write JPEG comments as "parameters: <text>"
        if text.startswith("parameters:"):
            text = text.split(":", 1)[1].strip()
        return metadata.parse_parameters(text), width, height
    return None, width, height


# extensions we attempt in directory mode (text metadata carriers)
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def iter_images(path: Path) -> list[Path]:
    """The image files to process: ``path`` itself, or all images under it
    (recursive, deterministic case-insensitive order). Non-image suffixes
    are skipped in directory mode."""
    if not path.is_dir():
        return [path]
    out: list[Path] = []
    for root, dirs, files in os.walk(path):
        dirs.sort(key=str.lower)
        for f in sorted(files, key=str.lower):
            p = Path(root) / f
            if p.suffix.lower() in _IMAGE_SUFFIXES:
                out.append(p)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pngmeta",
        description="Print an image's generation metadata as imagagen-format JSON.",
    )
    parser.add_argument("image", help="image file (PNG/JPEG/WebP/...) or a "
                        "directory (processed recursively, one streaming "
                        "line per file)")
    parser.add_argument(
        "--styles",
        type=Path,
        default=_PROJECT_ROOT / "user" / "styles.csv",
        help="styles CSV used to peel applied styles out of expanded "
        "A1111/Forge prompts (default: this install's user/styles.csv)",
    )
    parser.add_argument(
        "--no-styles",
        action="store_true",
        help="do not attempt style extraction (keep the expanded prompt verbatim)",
    )
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="do not resolve LoRAs/checkpoint against this install "
        "(keep the recorded names/hashes, no model_config/model_family)",
    )
    parser.add_argument(
        "--extras",
        action="store_true",
        help="keep A1111/Forge-only metadata keys (Hires ..., VAE, ...) "
        "that imagagen would not write",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="print the parsed metadata verbatim (no format conversion)",
    )
    args = parser.parse_args(argv)

    path = Path(args.image)
    if not path.is_file() and not path.is_dir():
        print(f"pngmeta: no such file or directory: {path}", file=sys.stderr)
        return 2
    dir_mode = path.is_dir()

    style_store: StyleStore | None = None
    if not args.no_styles and args.styles.is_file():
        style_store = StyleStore(args.styles)
    install: Install | None = None
    if not args.no_install:
        try:
            install = Install(load_config(_PROJECT_ROOT))
        except Exception as exc:
            print(f"pngmeta: install resolution unavailable ({exc}); "
                  "keeping recorded model + LoRA names", file=sys.stderr)

    rc = 0
    for p in iter_images(path):
        # one self-contained unit per file: everything is emitted (and
        # flushed) as we go, so an aborted run keeps the processed files
        try:
            meta, width, height = read_image_metadata(p)
        except Exception as exc:
            print(f"pngmeta: {p}: could not read image: {exc}", file=sys.stderr)
            rc = 1
            continue
        if meta is None:
            print(f"pngmeta: {p}: no generation metadata found", file=sys.stderr)
            rc = 1
            continue
        if args.raw:
            doc = meta
        else:
            doc = convert_to_imagagen(meta, width, height, style_store,
                                      install if meta.get("format") != metadata._FORMAT else None)
            if meta.get("format") != metadata._FORMAT:
                forge_version = meta.get("version")
                if forge_version:
                    print(f"pngmeta: {p}: A1111/Forge version {forge_version} "
                          f"(output version = imagagen {metadata._VERSION})",
                          file=sys.stderr)
                if install is None and meta.get("model"):
                    doc.pop("model_config", None)
                if (install is not None
                        and doc.get("model") == meta.get("model")):
                    print(f"pngmeta: {p}: checkpoint {meta['model']!r} not "
                          "found in this install; keeping recorded model + "
                          "hash", file=sys.stderr)
                if not args.extras:
                    doc = {k: v for k, v in doc.items()
                           if k in _CANONICAL_KEYS}
        if dir_mode:
            # streaming: one "<quoted filename>": <meta>, line per file,
            # flushed so partial output survives an abort
            print(f"{json.dumps(str(p))}: "
                  f"{json.dumps(doc, ensure_ascii=False)},", flush=True)
        else:
            print(json.dumps(doc, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
