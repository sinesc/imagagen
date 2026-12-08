"""Synthetic LoRA ``.safetensors`` fixtures for the parser unit tests.

Real LoRA checkpoints live in the gitignored ``loras/`` tree and are not
part of a checkout, so the parser tests build their own files. Each
builder reproduces the KEY NAMING and MODULE COVERAGE of one supported
on-disk format (that is what the parsers care about) with a small rank,
so a file costs a few MB instead of hundreds.

Tensor shapes come from the parsers' own mapping tables
(``map_base_key`` / ``module_in_features``), which keeps the fixtures
consistent with the module widths the parsers expect.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file

BF16 = torch.bfloat16


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _ab(rank: int, out: int, in_: int, gen: torch.Generator):
    """An A/B pair with the shapes a real LoRA would carry."""
    A = torch.randn(rank, in_, generator=gen).to(BF16)
    B = torch.randn(out, rank, generator=gen).to(BF16)
    return A, B


def _save(path: Path, tensors: dict[str, torch.Tensor]) -> Path:
    save_file(tensors, str(path))
    return path


# ---------------------------------------------------------------- Krea 2 ----

#: diffusers-format sub-key -> (our module part, out rows, in columns) of
#: the main blocks; the txtfusion blocks use the same sub-keys with their
#: own widths (see ``backends/krea2/lora.py``).
K2_DIFFUSERS_SUBKEYS = {
    "attn.to_q": "attn.wq",
    "attn.to_k": "attn.wk",
    "attn.to_v": "attn.wv",
    "attn.to_gate": "attn.gate",
    # the trailing .0 exercises the dot-0 stripping
    "attn.to_out.0": "attn.wo",
    "ff.gate": "mlp.gate",
    "ff.up": "mlp.up",
    "ff.down": "mlp.down",
}

#: native module part -> (out rows, in columns)
K2_MAIN = {
    "attn.wq": (6144, 6144), "attn.wk": (1536, 6144), "attn.wv": (1536, 6144),
    "attn.gate": (6144, 6144), "attn.wo": (6144, 6144),
    "mlp.gate": (16384, 6144), "mlp.up": (16384, 6144),
    "mlp.down": (6144, 16384),
}
K2_TXTFUSION = {
    "attn.wq": (2560, 2560), "attn.wk": (2560, 2560), "attn.wv": (2560, 2560),
    "attn.gate": (2560, 2560), "attn.wo": (2560, 2560),
    "mlp.gate": (6912, 2560), "mlp.up": (6912, 2560),
    "mlp.down": (2560, 6912),
}
#: the top-level (non-block) projections the flat native format also
#: carries: module -> (out rows, in columns)
K2_TOP = {
    "first": (6144, 64), "last.linear": (64, 6144),
    "tmlp.0": (6144, 6144), "tmlp.2": (6144, 16384),
    "txtmlp.1": (6144, 2560), "txtmlp.3": (6144, 16384),
    "tproj.1": (36864, 256), "txtfusion.projector": (1, 2560),
}

K2_GROUPS = ("layerwise_blocks", "refiner_blocks")


def k2_block_modules(main_blocks=range(28), txtfusion_blocks=range(2)):
    """Every block-level Krea 2 module the LoRA formats cover."""
    mods = [f"blocks.{n}.{part}" for n in main_blocks for part in K2_MAIN]
    mods += [
        f"txtfusion.{group}.{n}.{part}"
        for group in K2_GROUPS
        for n in txtfusion_blocks
        for part in K2_TXTFUSION
    ]
    return mods


def _k2_shape(module: str) -> tuple[int, int]:
    """``module`` -> (out rows, in columns) of its weight."""
    if module in K2_TOP:
        return K2_TOP[module]
    table = K2_TXTFUSION if any(f".{g}." in module for g in K2_GROUPS) \
        else K2_MAIN
    for part, shape in table.items():
        if module.endswith(f".{part}"):
            return shape
    raise KeyError(module)


def krea2_diffusers_lora(path: Path, *, rank: int = 8,
                         main_blocks=range(28), txtfusion_blocks=range(2),
                         seed: int = 0) -> Path:
    """Diffusers naming: ``transformer.transformer_blocks.N.*`` /
    ``transformer.text_fusion.<group>.N.*`` with ``.lora_A``/``.lora_B``
    and no alpha tensors (scale 1.0)."""
    gen = _gen(seed)
    tensors: dict[str, torch.Tensor] = {}
    for n in main_blocks:
        for sub, part in K2_DIFFUSERS_SUBKEYS.items():
            out, in_ = _k2_shape(f"blocks.{n}.{part}")
            A, B = _ab(rank, out, in_, gen)
            base = f"transformer.transformer_blocks.{n}.{sub}"
            tensors[f"{base}.lora_A.weight"] = A
            tensors[f"{base}.lora_B.weight"] = B
    for group in K2_GROUPS:
        for n in txtfusion_blocks:
            for sub, part in K2_DIFFUSERS_SUBKEYS.items():
                out, in_ = _k2_shape(f"txtfusion.{group}.{n}.{part}")
                A, B = _ab(rank, out, in_, gen)
                base = f"transformer.text_fusion.{group}.{n}.{sub}"
                tensors[f"{base}.lora_A.weight"] = A
                tensors[f"{base}.lora_B.weight"] = B
    return _save(path, tensors)


def krea2_native_lora(path: Path, *, rank: int = 1,
                      main_blocks=range(28), txtfusion_blocks=range(2),
                      seed: int = 1) -> Path:
    """ComfyUI native naming: ``diffusion_model.<our module name>`` with
    ``.lora_down``/``.lora_up`` (module names already ours)."""
    gen = _gen(seed)
    tensors: dict[str, torch.Tensor] = {}
    for module in k2_block_modules(main_blocks, txtfusion_blocks):
        out, in_ = _k2_shape(module)
        A, B = _ab(rank, out, in_, gen)
        base = f"diffusion_model.{module}"
        tensors[f"{base}.lora_down.weight"] = A
        tensors[f"{base}.lora_up.weight"] = B
    return _save(path, tensors)


def _flat_name(module: str) -> str:
    return "lora_unet_" + module.replace("_", "~").replace(".", "_").replace(
        "~", "_")


def krea2_flat_native_lora(path: Path, *, rank: int = 8, alpha: int | None = None,
                           main_blocks=range(28), txtfusion_blocks=range(2),
                           top: bool = True, seed: int = 2) -> Path:
    """ComfyUI flat native naming: ``lora_unet_<module with underscores>``
    plus an optional per-module ``.alpha`` scalar."""
    gen = _gen(seed)
    tensors: dict[str, torch.Tensor] = {}
    modules = k2_block_modules(main_blocks, txtfusion_blocks)
    if top:
        modules += list(K2_TOP)
    for module in modules:
        out, in_ = _k2_shape(module)
        A, B = _ab(rank, out, in_, gen)
        base = _flat_name(module)
        tensors[f"{base}.lora_down.weight"] = A
        tensors[f"{base}.lora_up.weight"] = B
        if alpha is not None:
            tensors[f"{base}.alpha"] = torch.tensor(float(alpha))
    return _save(path, tensors)


def krea2_lokr_lora(path: Path, modules: list[str], *, factor: tuple[int, int] = (8, 8),
                    alpha_sentinel: bool = True, seed: int = 3) -> Path:
    """Full-matrix LoKr (ai-toolkit) in native naming: ``.lokr_w1`` +
    ``.lokr_w2`` whose Kronecker product is the module weight, plus the
    ai-toolkit alpha sentinel (ignored by the parser -> scale 1.0)."""
    gen = _gen(seed)
    f0, f1 = factor
    tensors: dict[str, torch.Tensor] = {}
    for module in modules:
        out, in_ = _k2_shape(module)
        assert out % f0 == 0 and in_ % f1 == 0, f"{module} not divisible by {factor}"
        tensors[f"diffusion_model.{module}.lokr_w1"] = \
            torch.randn(f0, f1, generator=gen).to(BF16)
        tensors[f"diffusion_model.{module}.lokr_w2"] = \
            torch.randn(out // f0, in_ // f1, generator=gen).to(BF16)
        if alpha_sentinel:
            tensors[f"diffusion_model.{module}.alpha"] = \
                torch.tensor(9999220736.0)
    return _save(path, tensors)


def krea2_dora_lora(path: Path, modules: list[str], *, rank: int = 32,
                    alpha: int = 16, flat: bool = True,
                    seed: int = 4) -> Path:
    """DoRA: a LoRA pair plus the INPUT-axis ``.dora_scale``
    (``[1, in_features]``), in flat native naming by default."""
    gen = _gen(seed)
    tensors: dict[str, torch.Tensor] = {}
    for module in modules:
        out, in_ = _k2_shape(module)
        A, B = _ab(rank, out, in_, gen)
        base = _flat_name(module) if flat else f"diffusion_model.{module}"
        tensors[f"{base}.lora_down.weight"] = A
        tensors[f"{base}.lora_up.weight"] = B
        tensors[f"{base}.dora_scale"] = \
            (torch.rand(1, in_, generator=gen) * 0.4 + 0.8).to(BF16)
        tensors[f"{base}.alpha"] = torch.tensor(float(alpha))
    return _save(path, tensors)


# --------------------------------------------------------------- Z-Image ----

#: official-naming sub-key -> (out rows of the mapped slice, in columns);
#: the trailing ``.0`` on ``to_out.0`` exercises the dot-0 stripping.
ZI_MAIN_TARGETS = {
    "attention.to_q": (3840, 3840),
    "attention.to_k": (3840, 3840),
    "attention.to_v": (3840, 3840),
    "attention.to_out.0": (3840, 3840),
    "feed_forward.w1": (10240, 3840),
    "feed_forward.w2": (3840, 10240),
    "feed_forward.w3": (10240, 3840),
    "adaLN_modulation": (15360, 256),
}

#: export-naming block targets: verbatim (fused) module path ->
#: (out rows, in columns). The context refiners have no adaLN layer.
_ZI_EXPORT_BASE = {
    "attention.qkv": (11520, 3840),
    "attention.out": (3840, 3840),
    "feed_forward.w1": (10240, 3840),
    "feed_forward.w2": (3840, 10240),
    "feed_forward.w3": (10240, 3840),
    "adaLN_modulation.0": (15360, 256),
}
ZI_EXPORT_BLOCKS = {
    "layers": _ZI_EXPORT_BASE,
    "noise_refiner": _ZI_EXPORT_BASE,
    "context_refiner": {k: v for k, v in _ZI_EXPORT_BASE.items()
                        if k != "adaLN_modulation.0"},
}

#: export-naming globals: module path -> (out rows, in columns)
ZI_EXPORT_GLOBALS = {
    "x_embedder": (3840, 64),
    "cap_embedder.1": (3840, 2560),
    "t_embedder.mlp.0": (1024, 256),
    "t_embedder.mlp.2": (256, 1024),
    "final_layer.linear": (64, 3840),
    "final_layer.adaLN_modulation.1": (3840, 256),
}

#: export-naming direct parameter deltas: module path -> (attr, shape)
ZI_EXPORT_PARAMS = {
    "layers.{n}.attention.q_norm": ("weight", (128,)),
    "layers.{n}.attention.k_norm": ("weight", (128,)),
    "layers.{n}.attention_norm1": ("weight", (3840,)),
    "layers.{n}.attention_norm2": ("weight", (3840,)),
    "layers.{n}.ffn_norm1": ("weight", (3840,)),
    "layers.{n}.ffn_norm2": ("weight", (3840,)),
    "layers.{n}.adaLN_modulation.0": ("bias", (15360,)),
    "noise_refiner.{n}.attention.q_norm": ("weight", (128,)),
    "noise_refiner.{n}.attention.k_norm": ("weight", (128,)),
    "noise_refiner.{n}.attention_norm1": ("weight", (3840,)),
    "noise_refiner.{n}.attention_norm2": ("weight", (3840,)),
    "noise_refiner.{n}.ffn_norm1": ("weight", (3840,)),
    "noise_refiner.{n}.ffn_norm2": ("weight", (3840,)),
    "noise_refiner.{n}.adaLN_modulation.0": ("bias", (15360,)),
    "context_refiner.{n}.attention.q_norm": ("weight", (128,)),
    "context_refiner.{n}.attention.k_norm": ("weight", (128,)),
    "context_refiner.{n}.attention_norm1": ("weight", (3840,)),
    "context_refiner.{n}.attention_norm2": ("weight", (3840,)),
    "context_refiner.{n}.ffn_norm1": ("weight", (3840,)),
    "context_refiner.{n}.ffn_norm2": ("weight", (3840,)),
    "cap_embedder.0": ("weight", (2560,)),
    "x_embedder": ("bias", (3840,)),
    "cap_embedder.1": ("bias", (3840,)),
    "t_embedder.mlp.0": ("bias", (1024,)),
    "t_embedder.mlp.2": ("bias", (256,)),
    "final_layer.linear": ("bias", (64,)),
    "final_layer.adaLN_modulation.1": ("bias", (3840,)),
}


def zimage_official_lora(path: Path, *, rank: int = 8, n_layers: int = 30,
                         seed: int = 5) -> Path:
    """Official naming: ``diffusion_model.layers.N.attention.to_q.
    lora_A.weight`` and friends (unfused q/k/v -> slices of the fused
    ``qkv``), no alpha tensors."""
    gen = _gen(seed)
    tensors: dict[str, torch.Tensor] = {}
    for n in range(n_layers):
        for sub, (out, in_) in ZI_MAIN_TARGETS.items():
            A, B = _ab(rank, out, in_, gen)
            base = f"diffusion_model.layers.{n}.{sub}"
            tensors[f"{base}.lora_A.weight"] = A
            tensors[f"{base}.lora_B.weight"] = B
    return _save(path, tensors)


def zimage_export_lora(path: Path, *, rank: int = 8, n_layers: int = 30,
                       n_refiners: int = 2, seed: int = 6) -> Path:
    """Export naming: verbatim fused module paths with ``lora_down``/
    ``lora_up`` pairs over the main blocks, both refiner stacks, the
    embedders and the final layer, plus raw ``.diff``/``.diff_b``
    parameter deltas."""
    gen = _gen(seed)
    tensors: dict[str, torch.Tensor] = {}
    for kind, table in ZI_EXPORT_BLOCKS.items():
        for n in range(n_layers if kind == "layers" else n_refiners):
            for sub, (out, in_) in table.items():
                A, B = _ab(rank, out, in_, gen)
                base = f"diffusion_model.{kind}.{n}.{sub}"
                tensors[f"{base}.lora_down.weight"] = A
                tensors[f"{base}.lora_up.weight"] = B
    for module, (out, in_) in ZI_EXPORT_GLOBALS.items():
        A, B = _ab(rank, out, in_, gen)
        base = f"diffusion_model.{module}"
        tensors[f"{base}.lora_down.weight"] = A
        tensors[f"{base}.lora_up.weight"] = B
    for template, (attr, shape) in ZI_EXPORT_PARAMS.items():
        if "{n}" in template:
            ns = range(n_layers if template.startswith("layers.")
                       else n_refiners)
        else:
            ns = range(1)
        for n in ns:
            module = template.format(n=n)
            key = f"diffusion_model.{module}.{'diff_b' if attr == 'bias' else 'diff'}"
            tensors[key] = torch.randn(*shape, generator=gen).to(BF16)
    return _save(path, tensors)


# ----------------------------------------------------------------- Flux ----

#: double-block attention projections: sub-key -> (out rows, in columns)
FLUX_DOUBLE_TARGETS = {
    "attn.to_q": (3072, 3072),
    "attn.to_k": (3072, 3072),
    "attn.to_v": (3072, 3072),
    "attn.add_q_proj": (3072, 3072),
    "attn.add_k_proj": (3072, 3072),
    "attn.add_v_proj": (3072, 3072),
    "attn.to_out.0": (3072, 3072),
    "attn.to_add_out": (3072, 3072),
}

#: single-block q/k/v, all landing in ``linear1``
FLUX_SINGLE_TARGETS = {
    "attn.to_q": (3072, 3072),
    "attn.to_k": (3072, 3072),
    "attn.to_v": (3072, 3072),
}


def flux_standard_lora(path: Path, *, rank: int = 16, n_double: int = 19,
                       n_single: int = 38, seed: int = 7) -> Path:
    """Standard (unfused) Flux naming: ``transformer.transformer_blocks.N.
    attn.*`` / ``transformer.single_transformer_blocks.N.attn.*`` with
    ``.lora_A``/``.lora_B`` and no alpha tensors."""
    gen = _gen(seed)
    tensors: dict[str, torch.Tensor] = {}
    for n in range(n_double):
        for sub, (out, in_) in FLUX_DOUBLE_TARGETS.items():
            A, B = _ab(rank, out, in_, gen)
            base = f"transformer.transformer_blocks.{n}.{sub}"
            tensors[f"{base}.lora_A.weight"] = A
            tensors[f"{base}.lora_B.weight"] = B
    for n in range(n_single):
        for sub, (out, in_) in FLUX_SINGLE_TARGETS.items():
            A, B = _ab(rank, out, in_, gen)
            base = f"transformer.single_transformer_blocks.{n}.{sub}"
            tensors[f"{base}.lora_A.weight"] = A
            tensors[f"{base}.lora_B.weight"] = B
    return _save(path, tensors)
