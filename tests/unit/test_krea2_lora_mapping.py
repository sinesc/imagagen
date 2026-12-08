"""Key mapping for Krea 2 LoRAs (imagagen.backends.krea2.lora).

The three supported on-disk formats are exercised with synthetic files
(:mod:`lora_fixtures`, because real LoRAs are gitignored), each carrying
the module coverage of its format:

- **diffusers naming** (``transformer.`` prefix): 256 rank-8 bf16 pairs
  over the 28 main blocks (``attn.to_q|to_k|to_v|to_gate|to_out.0``,
  ``ff.gate|up|down``) and the txtfusion layerwise + refiner blocks.
  No alpha tensors (scale 1.0).
- **native naming** (``diffusion_model.`` prefix, module names already
  ours): identity-mapped.
- **flat native naming** (``lora_unet_*`` with underscores for dots):
  additionally targets the top-level projections.
"""

from collections import Counter

import pytest
import torch
from lora_fixtures import (
    K2_GROUPS,
    K2_MAIN,
    K2_TOP,
    K2_TXTFUSION,
    krea2_diffusers_lora,
    krea2_flat_native_lora,
    krea2_native_lora,
)

from imagagen.backends.krea2.lora import (
    map_base_key,
    parse_krea2_lora,
)

MAIN_PARTS = tuple(K2_MAIN)
TXTFUSION_PARTS = tuple(K2_TXTFUSION)
N_TXTFUSION_BLOCKS = 2  # per group, as the fixtures generate


def _by_module(specs):
    by = {}
    for s in specs:
        by.setdefault(s.module, []).append(s)
    return by


class TestMapBaseKey:
    def test_main_block_targets(self):
        assert map_base_key("transformer_blocks.0.attn.to_q") == \
            ("blocks.0.attn.wq", 0, 6144)
        assert map_base_key("transformer_blocks.1.attn.to_k") == \
            ("blocks.1.attn.wk", 0, 1536)
        assert map_base_key("transformer_blocks.2.attn.to_v") == \
            ("blocks.2.attn.wv", 0, 1536)
        assert map_base_key("transformer_blocks.3.attn.to_gate") == \
            ("blocks.3.attn.gate", 0, 6144)
        # the trailing .0 is stripped by the parser; the table key is to_out
        assert map_base_key("transformer_blocks.4.attn.to_out") == \
            ("blocks.4.attn.wo", 0, 6144)
        assert map_base_key("transformer_blocks.0.ff.gate") == \
            ("blocks.0.mlp.gate", 0, 16384)
        assert map_base_key("transformer_blocks.0.ff.up") == \
            ("blocks.0.mlp.up", 0, 16384)
        assert map_base_key("transformer_blocks.0.ff.down") == \
            ("blocks.0.mlp.down", 0, 6144)

    def test_txtfusion_targets(self):
        for group in ("layerwise_blocks", "refiner_blocks"):
            assert map_base_key(f"text_fusion.{group}.0.attn.to_q") == \
                (f"txtfusion.{group}.0.attn.wq", 0, 2560)
            assert map_base_key(f"text_fusion.{group}.0.attn.to_k") == \
                (f"txtfusion.{group}.0.attn.wk", 0, 2560)
            assert map_base_key(f"text_fusion.{group}.0.attn.to_gate") == \
                (f"txtfusion.{group}.0.attn.gate", 0, 2560)
            assert map_base_key(f"text_fusion.{group}.0.attn.to_out") == \
                (f"txtfusion.{group}.0.attn.wo", 0, 2560)
            assert map_base_key(f"text_fusion.{group}.0.ff.gate") == \
                (f"txtfusion.{group}.0.mlp.gate", 0, 6912)
            assert map_base_key(f"text_fusion.{group}.0.ff.down") == \
                (f"txtfusion.{group}.0.mlp.down", 0, 2560)

    def test_native_top_level_targets(self):
        assert map_base_key("first") == ("first", 0, 6144)
        assert map_base_key("last.linear") == ("last.linear", 0, 64)
        assert map_base_key("tmlp.0") == ("tmlp.0", 0, 6144)
        assert map_base_key("tmlp.2") == ("tmlp.2", 0, 6144)
        assert map_base_key("txtmlp.1") == ("txtmlp.1", 0, 6144)
        assert map_base_key("txtmlp.3") == ("txtmlp.3", 0, 6144)
        assert map_base_key("tproj.1") == ("tproj.1", 0, 36864)
        assert map_base_key("txtfusion.projector") == \
            ("txtfusion.projector", 0, 1)

    def test_unknown_key_raises(self):
        with pytest.raises(ValueError):
            map_base_key("x_embedder")
        with pytest.raises(ValueError):
            map_base_key("transformer_blocks.0.attn.to_rope")
        with pytest.raises(ValueError):
            map_base_key("text_fusion.other_blocks.0.attn.to_q")
        with pytest.raises(ValueError):
            map_base_key("tmlp.1")  # a GELU index, not a linear


class TestParseKrea2Lora:
    def test_diffusers_naming(self, tmp_path):
        specs = parse_krea2_lora(
            krea2_diffusers_lora(tmp_path / "diffusers.safetensors", rank=8))
        assert len(specs) == 28 * 8 + 2 * N_TXTFUSION_BLOCKS * 8
        # every pair: rank 8, no alpha -> scale 1.0
        for s in specs:
            assert s.A.shape[0] == 8
            assert s.A.dtype == torch.bfloat16
            assert s.B.shape[0] == s.r1 - s.r0
            assert s.B.shape[1] == 8
            assert s.scale == 1.0
            assert s.r0 == 0
            assert s.swap is False
        # the expected key mix: 28 blocks * 8 targets + the two txtfusion
        # groups * 2 blocks * 8 targets
        blocks = [s for s in specs if s.module.startswith("blocks.")]
        txtfusion = [s for s in specs
                     if s.module.startswith("txtfusion.")]
        assert len(blocks) == 28 * 8
        assert len(txtfusion) == 2 * N_TXTFUSION_BLOCKS * 8
        # spot-check a few concrete (mapped module, rows, A/B shapes)
        by_mod = _by_module(specs)
        assert by_mod["blocks.0.attn.wq"][0].A.shape == (8, 6144)
        assert by_mod["blocks.0.attn.wq"][0].B.shape == (6144, 8)
        assert by_mod["blocks.0.attn.wk"][0].B.shape == (1536, 8)
        assert by_mod["blocks.27.mlp.down"][0].A.shape == (8, 16384)
        assert by_mod["blocks.27.mlp.down"][0].B.shape == (6144, 8)
        lw = [s for s in txtfusion if ".layerwise_blocks." in s.module]
        rf = [s for s in txtfusion if ".refiner_blocks." in s.module]
        assert len(lw) == N_TXTFUSION_BLOCKS * 8
        assert len(rf) == N_TXTFUSION_BLOCKS * 8
        assert by_mod["txtfusion.layerwise_blocks.0.mlp.gate"][0].B.shape == \
            (6912, 8)
        assert by_mod["txtfusion.refiner_blocks.0.attn.wq"][0].A.shape == \
            (8, 2560)
        # all 28 main blocks x 8 targets are covered exactly once
        assert Counter(s.module for s in blocks) == Counter(
            f"blocks.{n}.{part}"
            for n in range(28)
            for part in MAIN_PARTS
        )

    def test_missing_pair_raises(self, tmp_path):
        from safetensors.torch import save_file

        p = tmp_path / "bad.safetensors"
        save_file({
            "transformer.transformer_blocks.0.attn.to_q.lora_A.weight":
                torch.zeros(16, 6144, dtype=torch.bfloat16),
            # no B
        }, str(p))
        with pytest.raises(ValueError, match="incomplete"):
            parse_krea2_lora(p)

    def test_native_naming_is_identity_mapped(self, tmp_path):
        """Native naming (``diffusion_model.`` prefix, module names already
        ours) maps to the same module names."""
        specs = parse_krea2_lora(
            krea2_native_lora(tmp_path / "native.safetensors", rank=1))
        assert len(specs) == 28 * 8 + 2 * N_TXTFUSION_BLOCKS * 8
        for s in specs:
            assert s.r0 == 0
            assert s.scale == 1.0
            assert s.swap is False
            assert s.B.shape[0] > 0
            assert s.B.shape[1] == s.A.shape[0]
        by_mod = _by_module(specs)
        assert Counter(s.module for s in specs) == Counter(
            f"blocks.{n}.{part}"
            for n in range(28)
            for part in MAIN_PARTS
        ) | Counter(
            f"txtfusion.{g}.{n}.{part}"
            for g in K2_GROUPS
            for n in range(N_TXTFUSION_BLOCKS)
            for part in TXTFUSION_PARTS
        )
        # native names are identity: module names match the source keys
        assert by_mod["blocks.0.attn.wq"][0].A.shape == (1, 6144)
        assert by_mod["blocks.0.attn.wk"][0].B.shape == (1536, 1)
        assert by_mod["txtfusion.refiner_blocks.1.mlp.down"][0].B.shape == \
            (2560, 1)

    def test_flat_native_naming(self, tmp_path):
        """Flat native naming (``lora_unet_*`` with underscores for dots):
        rank 32, alpha 32 (scale 1.0), and it also targets the top-level
        projections."""
        specs = parse_krea2_lora(
            krea2_flat_native_lora(tmp_path / "flat.safetensors",
                                   rank=32, alpha=32))
        assert len(specs) == 28 * 8 + 2 * N_TXTFUSION_BLOCKS * 8 + len(K2_TOP)
        for s in specs:
            assert s.A.shape[0] == 32
            assert s.scale == 1.0
            assert s.r0 == 0
            assert s.swap is False
            assert s.B.shape[0] == s.r1 - s.r0
            assert s.B.shape[1] == 32
        by_mod = _by_module(specs)
        assert Counter(s.module for s in specs) == Counter(
            f"blocks.{n}.{part}"
            for n in range(28)
            for part in MAIN_PARTS
        ) | Counter(
            f"txtfusion.{g}.{n}.{part}"
            for g in K2_GROUPS
            for n in range(N_TXTFUSION_BLOCKS)
            for part in TXTFUSION_PARTS
        ) | Counter(K2_TOP.keys())
        # spot-check the flat->native conversion + A/B dims
        assert by_mod["blocks.0.attn.wq"][0].A.shape == (32, 6144)
        assert by_mod["blocks.0.attn.wk"][0].B.shape == (1536, 32)
        assert by_mod["first"][0].A.shape == (32, 64)
        assert by_mod["first"][0].B.shape == (6144, 32)
        assert by_mod["last.linear"][0].A.shape == (32, 6144)
        assert by_mod["last.linear"][0].B.shape == (64, 32)
        assert by_mod["txtmlp.1"][0].A.shape == (32, 2560)
        assert by_mod["txtmlp.3"][0].B.shape == (6144, 32)
        assert by_mod["tproj.1"][0].B.shape == (36864, 32)
        assert by_mod["txtfusion.projector"][0].A.shape == (32, 2560)
        assert by_mod["txtfusion.projector"][0].B.shape == (1, 32)

    def test_flat_alpha_scales_the_delta(self, tmp_path):
        """A flat native file whose alpha differs from the rank scales the
        delta by alpha / rank."""
        specs = parse_krea2_lora(
            krea2_flat_native_lora(tmp_path / "alpha.safetensors",
                                   rank=8, alpha=4,
                                   main_blocks=range(1),
                                   txtfusion_blocks=range(0)))
        assert len(specs) == 8 + len(K2_TOP)
        assert all(s.scale == 0.5 for s in specs)

    def test_flat_unknown_key_raises(self, tmp_path):
        from safetensors.torch import save_file

        p = tmp_path / "bad.safetensors"
        save_file({
            "lora_unet_bogus_module.lora_down.weight":
                torch.zeros(32, 8, dtype=torch.bfloat16),
            "lora_unet_bogus_module.lora_up.weight":
                torch.zeros(8, 32, dtype=torch.bfloat16),
        }, str(p))
        with pytest.raises(ValueError, match="unknown Krea 2 LoRA key"):
            parse_krea2_lora(p)

    def test_unknown_module_raises(self, tmp_path):
        from safetensors.torch import save_file

        p = tmp_path / "bad.safetensors"
        save_file({
            "transformer.bogus_module.lora_A.weight":
                torch.zeros(16, 8, dtype=torch.bfloat16),
            "transformer.bogus_module.lora_B.weight":
                torch.zeros(8, 16, dtype=torch.bfloat16),
        }, str(p))
        with pytest.raises(ValueError, match="unknown Krea 2 LoRA key"):
            parse_krea2_lora(p)

    def test_unknown_native_key_raises(self, tmp_path):
        from safetensors.torch import save_file

        p = tmp_path / "bad.safetensors"
        save_file({
            "diffusion_model.blocks.0.attn.to_q.lora_A.weight":
                torch.zeros(16, 6144, dtype=torch.bfloat16),
            "diffusion_model.blocks.0.attn.to_q.lora_B.weight":
                torch.zeros(6144, 16, dtype=torch.bfloat16),
        }, str(p))
        with pytest.raises(ValueError, match="unknown Krea 2 LoRA key"):
            parse_krea2_lora(p)
