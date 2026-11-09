import io
import json
import sys

from PIL import Image, PngImagePlugin

from imagagen import metadata, pngmeta
from imagagen.pngmeta import (
    Install,
    convert_to_imagagen,
    main,
    read_image_metadata,
)
from imagagen.styles import Style, StyleStore


def _forge_text() -> str:
    return (
        "masterpiece, (x:1.2) <lora:mylora:0.8>, stylepos\n"
        "Negative prompt: ugly, styleneg\n"
        "Steps: 25, Sampler: Euler a, Schedule type: Karras, CFG scale: 7, "
        "Seed: 42, Denoising strength: 0.7, Model: sd_xl.safetensors, "
        "Model hash: 36ed1679, Version: v1.9.1, VAE: fp16"
    )


def _save_png(path, params_text: str, size=(1024, 1024)):
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", params_text)
    Image.new("RGB", size, "blue").save(path, pnginfo=info)


def test_forge_normalized_to_imagagen_shape(tmp_path, capsys):
    p = tmp_path / "forge.png"
    _save_png(p, _forge_text())
    meta, w, h = read_image_metadata(p)
    doc = convert_to_imagagen(meta, w, h)
    assert doc["format"] == "imagagen"
    # the document is written by imagagen, so version = imagagen version
    assert doc["version"] == metadata._VERSION
    # LoRA tokens come out of the prompt and into loras entries
    assert doc["loras"] == ["mylora@0.8"]
    assert "<lora:" not in doc["prompt"]
    # Forge "Schedule type" becomes our "scheduler" key
    assert doc["scheduler"] == "Karras"
    assert "Schedule type" not in doc
    assert doc["steps"] == 25 and doc["cfg"] == 7.0 and doc["seed"] == 42
    assert doc["denoise"] == 0.7
    assert (doc["width"], doc["height"]) == (1024, 1024)
    # Forge extras survive convert() (the CLI filters them without --extras)
    assert doc["VAE"] == "fp16"
    # canonical keys precede the extras
    keys = list(doc)
    assert keys.index("format") < keys.index("prompt") < keys.index("VAE")


def test_cli_output_drops_forge_extras(tmp_path, capsys):
    p = tmp_path / "forge.png"
    _save_png(p, _forge_text())
    rc = main([str(p), "--no-install", "--no-styles"])
    out = capsys.readouterr().out
    assert rc == 0
    doc = json.loads(out)
    # exactly the keys imagagen would write
    assert "VAE" not in doc and "Schedule type" not in doc
    from imagagen.pngmeta import _CANONICAL_KEYS

    assert set(doc) <= _CANONICAL_KEYS
    assert doc["scheduler"] == "Karras"
    assert doc["version"] == metadata._VERSION


def test_cli_extras_keeps_forge_keys(tmp_path, capsys):
    p = tmp_path / "forge.png"
    _save_png(p, _forge_text())
    rc = main([str(p), "--no-install", "--no-styles", "--extras"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert doc["VAE"] == "fp16"


def test_cli_raw_output(tmp_path, capsys):
    p = tmp_path / "forge.png"
    _save_png(p, _forge_text())
    rc = main([str(p), "--raw"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0
    # verbatim legacy parse: Forge key spellings, no format key
    assert "format" not in doc
    assert doc["Schedule type"] == "Karras"
    assert doc["VAE"] == "fp16"


def test_a1111_fused_sampler_split(tmp_path):
    text = (
        "a fox\nNegative prompt: n\n"
        "Steps: 20, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 1, "
        "Size: 1024x1024, Model: m.safetensors, Model hash: abc"
    )
    p = tmp_path / "a1111.png"
    _save_png(p, text)
    meta, w, h = read_image_metadata(p)
    doc = convert_to_imagagen(meta, w, h)
    assert doc["sampler"] == "DPM++ 2M"
    assert doc["scheduler"] == "Karras"


def test_scheduler_value_canonicalized(tmp_path):
    text = (
        "a fox\nNegative prompt: n\n"
        "Steps: 20, Sampler: Euler a, Scheduler: karras, CFG scale: 7, "
        "Seed: 1, Size: 1024x1024, Model: m.safetensors, Model hash: abc"
    )
    p = tmp_path / "a1111.png"
    _save_png(p, text)
    meta, w, h = read_image_metadata(p)
    doc = convert_to_imagagen(meta, w, h)
    assert doc["scheduler"] == "Karras"


def test_install_resolution(tmp_path, capsys):
    # a minimal fake install: one SDXL checkpoint + the Forge image naming it
    (tmp_path / "models" / "sdxl").mkdir(parents=True)
    ckpt = tmp_path / "models" / "sdxl" / "boho.safetensors"
    ckpt.write_bytes(b"x" * 1000)
    from imagagen.config import load_config

    install = Install(load_config(tmp_path))
    text = _forge_text().replace("sd_xl.safetensors", "boho.safetensors")
    p = tmp_path / "forge.png"
    _save_png(p, text)
    meta, w, h = read_image_metadata(p)
    doc = convert_to_imagagen(meta, w, h, None, install)
    assert doc["model"] == "boho"  # imagagen model id (family-relative, no ext)
    assert doc["model_family"] == "sdxl"
    assert doc["model_config"] == "boho"  # default configuration name
    # imagagen's md5[:16] hash replaces Forge's 10-char hash
    import hashlib

    assert doc["model_hash"] == hashlib.md5(b"x" * 1000).hexdigest()[:16]
    # Forge's lora_hashes key is dropped after LoRA resolution
    assert "lora_hashes" not in doc


def test_install_missing_checkpoint_keeps_recorded(tmp_path):
    (tmp_path / "models").mkdir()
    from imagagen.config import load_config

    install = Install(load_config(tmp_path))
    p = tmp_path / "forge.png"
    _save_png(p, _forge_text())
    meta, w, h = read_image_metadata(p)
    doc = convert_to_imagagen(meta, w, h, None, install)
    assert doc["model"] == "sd_xl.safetensors"
    assert doc["model_hash"] == "36ed1679"
    assert "model_config" not in doc and "model_family" not in doc


def test_forge_size_falls_back_to_image_size(tmp_path):
    p = tmp_path / "forge.png"
    _save_png(p, _forge_text(), size=(512, 768))  # no "Size:" key in text
    meta, w, h = read_image_metadata(p)
    doc = convert_to_imagagen(meta, w, h)
    assert (doc["width"], doc["height"]) == (512, 768)


def test_own_json_passes_through_verbatim(tmp_path):
    params = metadata.build_parameters(
        prompt="a fox # comment", negative_prompt="n", steps=20, sampler="Euler",
        scheduler="Simple", cfg=5.0, seed=7, width=64, height=64,
        model_name="sdxl/x", model_hash="abc",
    )
    p = tmp_path / "own.png"
    _save_png(p, params, size=(64, 64))
    meta, w, h = read_image_metadata(p)
    doc = convert_to_imagagen(meta, w, h)
    assert doc == meta  # already our format: untouched
    assert doc["prompt"] == "a fox # comment"


def test_styles_peeled_via_store(tmp_path):
    p = tmp_path / "forge.png"
    _save_png(p, _forge_text())
    store = StyleStore(tmp_path / "styles.csv")
    store.save(Style(name="S", prompt="stylepos", negative_prompt="styleneg"))
    meta, w, h = read_image_metadata(p)
    doc = convert_to_imagagen(meta, w, h, store)
    assert [s["name"] for s in doc["styles"]] == ["S"]
    assert "stylepos" not in doc["prompt"]
    assert "styleneg" not in doc["negative_prompt"]


def test_jpeg_comment_fallback(tmp_path):
    # A1111/Forge store the parameters text in the JPEG comment
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), "red").save(
        buf, format="JPEG", comment=("parameters: " + _forge_text()).encode()
    )
    p = tmp_path / "forge.jpg"
    p.write_bytes(buf.getvalue())
    meta, w, h = read_image_metadata(p)
    doc = convert_to_imagagen(meta, w, h)
    assert doc["format"] == "imagagen"
    assert doc["seed"] == 42
    assert (doc["width"], doc["height"]) == (64, 32)


class _FlushCounter:
    """stdout wrapper counting flush() calls (streaming assertion helper)."""

    def __init__(self, inner):
        self.inner = inner
        self.flushes = 0

    def write(self, s):
        return self.inner.write(s)

    def flush(self):
        self.flushes += 1
        self.inner.flush()

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _make_tree(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    _save_png(tmp_path / "a.png", _forge_text())
    own = metadata.build_parameters(
        prompt="own", negative_prompt="", steps=5, sampler="Euler",
        scheduler="Karras", cfg=1.0, seed=3, width=8, height=8,
        model_name="m", model_hash="h",
    )
    _save_png(sub / "b.png", own, size=(8, 8))
    Image.new("RGB", (4, 4)).save(sub / "plain.png")  # no metadata
    (tmp_path / "notes.txt").write_text("x")  # skipped suffix
    return tmp_path


def test_directory_streaming_output(tmp_path, capsys, monkeypatch):
    tree = _make_tree(tmp_path)
    counter = _FlushCounter(sys.stdout)
    monkeypatch.setattr(sys, "stdout", counter)
    rc = main([str(tree), "--no-install", "--no-styles"])
    monkeypatch.undo()
    res = capsys.readouterr()
    out, err = res.out, res.err
    assert rc == 1  # metadata-less file reported
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) == 2  # the two metadata-carrying images only
    entries = [json.loads("{" + ln.rstrip().rstrip(",") + "}") for ln in lines]
    # one {filename: meta} entry per file, deterministic sorted order
    assert entries[0][str(tree / "a.png")]["scheduler"] == "Karras"
    assert entries[1][str(tree / "sub" / "b.png")]["prompt"] == "own"
    # notes.txt is skipped, metadata-less plain.png reported on stderr
    assert "notes.txt" not in err
    assert "plain.png" in err
    assert counter.flushes >= 2


def test_directory_streams_per_file(tmp_path, monkeypatch, capsys):
    """Each file's meta is flushed BEFORE the next file is read."""
    tree = _make_tree(tmp_path)
    counter = _FlushCounter(sys.stdout)
    monkeypatch.setattr(sys, "stdout", counter)
    reads = []
    orig = pngmeta.read_image_metadata

    def spy(p):
        reads.append((str(p), counter.flushes))
        return orig(p)

    monkeypatch.setattr(pngmeta, "read_image_metadata", spy)
    rc = main([str(tree), "--no-install", "--no-styles"])
    monkeypatch.undo()
    assert rc == 1
    assert len(reads) == 3
    # reading b.png: a.png's line was already flushed; reading plain.png:
    # b.png flushed too (flushes >= number of already-emitted files)
    assert reads[1][1] >= 1
    assert reads[2][1] >= 2
