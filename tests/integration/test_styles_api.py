"""API tests for styles: CRUD, temporary styles, generation + PNG metadata."""

import io
import json

import pytest
from PIL import Image
from starlette.testclient import TestClient

from imagagen.app import create_app
from imagagen.backends import MockBackend
from imagagen.config import Config

CSV_HEADER = "name,prompt,negative_prompt,optgroup"


class RecordingBackend(MockBackend):
    """MockBackend that remembers the prompts the backend actually saw."""

    def __init__(self):
        super().__init__(steps_delay=0.0)
        self.requests = []

    def generate(self, request, progress=None):
        self.requests.append((request.prompt, request.negative_prompt))
        return super().generate(request, progress)


@pytest.fixture
def client(tmp_path):
    backend = RecordingBackend()
    app = create_app(config=Config(root=tmp_path), backend=backend)
    with TestClient(app) as c:
        c.backend = backend
        c.root = tmp_path
        yield c


def _seed_csv(client):
    (client.root / "user" / "styles.csv").write_text(
        "\n".join(
            [
                CSV_HEADER,
                'Cinematic,"cinematic film still {prompt} . moody",,"Photo Styles"',
                'Dunes,"in the dunes, white sand",,"Background"',
                'Negs,,"digital art, cartoon",Negatives',
            ]
        )
        + "\n",
        "utf-8",
    )


def test_styles_empty_default(client):
    r = client.get("/api/styles")
    assert r.status_code == 200
    assert r.json() == {"styles": []}


def test_styles_crud(client):
    _seed_csv(client)
    names = [s["name"] for s in client.get("/api/styles").json()["styles"]]
    assert names == ["Cinematic", "Dunes", "Negs"]

    # create
    r = client.post("/api/styles", json={
        "name": "Analog Film", "prompt": "analog film photo {prompt}",
        "negative_prompt": "clean", "optgroup": "Photo Styles",
    })
    assert r.status_code == 200
    # upsert by name
    r = client.post("/api/styles", json={
        "name": "Analog Film", "prompt": "vintage {prompt}",
    })
    assert r.status_code == 200
    styles = {s["name"]: s for s in client.get("/api/styles").json()["styles"]}
    assert styles["Analog Film"]["prompt"] == "vintage {prompt}"
    assert styles["Analog Film"]["optgroup"] == ""

    # validation: empty name -> 422
    assert client.post("/api/styles", json={"name": ""}).status_code == 422

    # delete
    r = client.post("/api/styles/delete", json={"name": "Dunes"})
    assert r.status_code == 200
    assert client.post("/api/styles/delete", json={"name": "Dunes"}).status_code == 404
    # disk file reflects the changes
    text = (client.root / "user" / "styles.csv").read_text("utf-8")
    assert "Dunes" not in text and "Analog Film" in text


def test_style_rename_edits_in_place(client):
    """Regression: editing a style's name used to upsert the NEW name and
    leave the old row behind, i.e. it duplicated the style instead of
    renaming it."""
    _seed_csv(client)
    r = client.post("/api/styles", json={
        "name": "Desert", "prompt": "in the desert", "optgroup": "Background",
        "old_name": "Dunes",
    })
    assert r.status_code == 200
    styles = {s["name"]: s for s in client.get("/api/styles").json()["styles"]}
    assert sorted(styles) == ["Cinematic", "Desert", "Negs"]
    assert styles["Desert"]["prompt"] == "in the desert"
    assert styles["Desert"]["optgroup"] == "Background"
    text = (client.root / "user" / "styles.csv").read_text("utf-8")
    assert "Dunes" not in text and "Desert" in text

    # unchanged name + old_name: still an in-place update
    client.post("/api/styles", json={
        "name": "Desert", "prompt": "dunes v2", "old_name": "Desert",
    })
    styles = {s["name"]: s for s in client.get("/api/styles").json()["styles"]}
    assert styles["Desert"]["prompt"] == "dunes v2"
    assert sorted(styles) == ["Cinematic", "Desert", "Negs"]

    # renaming a temporary style: it lands in the CSV under the new name and
    # the temporary is dropped (no "Lost" left in the Session group)
    client.post("/api/styles/temp", json={
        "styles": [{"name": "Lost", "prompt": "lost {prompt}"}],
    })
    client.post("/api/styles", json={
        "name": "Found", "prompt": "found", "old_name": "Lost",
    })
    styles = {s["name"]: s for s in client.get("/api/styles").json()["styles"]}
    assert "Lost" not in styles
    assert styles["Found"]["temporary"] is False
    assert "Found" in (client.root / "user" / "styles.csv").read_text("utf-8")


def test_styles_temporary(client):
    _seed_csv(client)
    r = client.post("/api/styles/temp", json={
        "styles": [
            {"name": "Cinematic", "prompt": "changed?"},  # exists: ignored
            {"name": "Lost", "prompt": "lost {prompt}", "negative_prompt": "x"},
        ]
    })
    assert r.status_code == 200
    styles = {s["name"]: s for s in r.json()["styles"]}
    assert styles["Cinematic"]["temporary"] is False
    assert styles["Cinematic"]["prompt"].startswith("cinematic film still")
    assert styles["Lost"]["temporary"] is True
    assert styles["Lost"]["optgroup"] == "Session"
    # never written to the CSV
    assert "Lost" not in (client.root / "user" / "styles.csv").read_text("utf-8")
    # a real style with the same name supersedes the temporary
    client.post("/api/styles", json={"name": "Lost", "prompt": "real now"})
    styles = {s["name"]: s for s in client.get("/api/styles").json()["styles"]}
    assert styles["Lost"]["temporary"] is False
    assert styles["Lost"]["prompt"] == "real now"


def _wait_thumb(client, ws, timeout: float = 15.0):
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            msg = ws.receive_json(mode="text")
        except Exception:
            break
        if msg.get("type") == "image":
            return msg
    raise TimeoutError("no image event")


def test_generate_applies_styles_and_metadata(client):
    _seed_csv(client)
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "a frog",
            "negative_prompt": "ugly",
            "width": 64, "height": 64, "steps": 2, "seed": 7,
            "styles": ["Cinematic", "Negs"],
        })
        assert r.status_code == 200
        _wait_thumb(client, ws)
    # the backend saw the APPLIED prompt (order: Cinematic, then Negs)
    prompt, negative = client.backend.requests[-1]
    assert prompt == "cinematic film still a frog . moody"
    assert negative == "ugly, digital art, cartoon"
    # the PNG metadata (JSON document) carries the RAW prompt + styles
    png = Image.open(io.BytesIO(client.get("/api/thumb/1/0.png").content))
    doc = json.loads(png.info["parameters"])
    assert doc["prompt"] == "a frog"
    assert doc["negative_prompt"] == "ugly"
    styles = doc["styles"]
    assert styles == [
        {"name": "Cinematic", "prompt": "cinematic film still {prompt} . moody",
         "negative_prompt": "", "enabled": True},
        {"name": "Negs", "prompt": "", "negative_prompt": "digital art, cartoon",
         "enabled": True},
    ]
    # /api/png-meta round-trips it (what the UI import consumes)
    r = client.post("/api/png-meta", content=client.get("/api/thumb/1/0.png").content)
    out = r.json()["meta"]
    assert out["prompt"] == "a frog"
    assert out["styles"][0]["name"] == "Cinematic"


def test_generate_ignores_comment_lines(client):
    """Comments (a # and everything after it on a line) are ignored
    during processing but stay in the raw prompt recorded in the
    metadata."""
    raw = "# top note\na frog\n# mid note\n\t# indented\nb"
    raw_negative = "ugly\n# no"
    # the token counter agrees with the comment-free equivalent
    assert client.post("/api/prompt-tokens", json={"prompt": raw}).json() == \
        client.post("/api/prompt-tokens", json={"prompt": "a frog\nb"}).json()
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": raw,
            "negative_prompt": raw_negative,
            "width": 64, "height": 64, "steps": 2, "seed": 7,
        })
        assert r.status_code == 200
        _wait_thumb(client, ws)
    # the backend saw the comment-free prompt
    prompt, negative = client.backend.requests[-1]
    assert prompt == "a frog\nb"
    assert negative == "ugly"
    # the PNG metadata (JSON document) carries the RAW prompt, comments
    # and newlines included
    png = Image.open(io.BytesIO(client.get("/api/thumb/1/0.png").content))
    doc = json.loads(png.info["parameters"])
    assert doc["prompt"] == raw
    assert doc["negative_prompt"] == raw_negative
    # import round-trips the raw prompt VERBATIM (comments and newlines
    # included -- no more comma-joining normalization for our own images)
    r = client.post("/api/png-meta", content=client.get("/api/thumb/1/0.png").content)
    assert r.json()["meta"]["prompt"] == raw


def test_generate_multiline_prompt_roundtrip(client):
    """Regression: the legacy text format lost newlines (multi-line
    negative prompt truncated, and the displaced meta line swallowed the
    other fields); the JSON document must keep them and every field."""
    raw = "line one\nline two"
    raw_negative = "bad one\nbad two"
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": raw, "negative_prompt": raw_negative,
            "width": 64, "height": 64, "steps": 2, "seed": 7,
        })
        assert r.status_code == 200
        _wait_thumb(client, ws)
    png = Image.open(io.BytesIO(client.get("/api/thumb/1/0.png").content))
    doc = json.loads(png.info["parameters"])
    assert doc["prompt"] == raw
    assert doc["negative_prompt"] == raw_negative
    assert doc["steps"] == 2
    assert doc["seed"] == 7
    assert (doc["width"], doc["height"]) == (64, 64)
    # import restores the newlines verbatim (no ", "-joining)
    out = client.post(
        "/api/png-meta", content=client.get("/api/thumb/1/0.png").content
    ).json()["meta"]
    assert out["prompt"] == raw
    assert out["negative_prompt"] == raw_negative
    assert out["steps"] == 2


def test_generate_wildcard_with_styles_keeps_styles_out_of_metadata(client, tmp_path):
    """Regression: a wildcard prompt used to store the FULLY resolved text
    in the PNG, which is the style-applied one -- importing it put the
    expanded prompt in the prompt box while the styles were selected on
    top of it (so generating again applied the styles twice). The metadata
    must store the RAW prompt with ONLY the wildcard picks applied."""
    _seed_csv(client)
    (tmp_path / "user" / "wildcards").mkdir(parents=True, exist_ok=True)
    (tmp_path / "user" / "wildcards" / "mood.txt").write_text(
        "sunny\nstormy\n", encoding="utf-8")
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "a __mood__ frog",
            "negative_prompt": "ugly",
            "width": 64, "height": 64, "steps": 2, "seed": 7,
            "styles": ["Cinematic", "Negs"],
        })
        assert r.status_code == 200
        _wait_thumb(client, ws)
    # the backend saw the style-applied AND wildcard-resolved prompt
    prompt, negative = client.backend.requests[-1]
    assert prompt in ("cinematic film still a sunny frog . moody",
                      "cinematic film still a stormy frog . moody")
    assert negative == "ugly, digital art, cartoon"
    png_bytes = client.get("/api/thumb/1/0.png").content
    doc = json.loads(Image.open(io.BytesIO(png_bytes)).info["parameters"])
    # the stored prompt: wildcard resolved, style text NOT applied
    assert doc["prompt"] in ("a sunny frog", "a stormy frog")
    assert doc["negative_prompt"] == "ugly"
    assert doc["styles"][0]["name"] == "Cinematic"
    # importing restores raw-style prompt + style list, so re-generating
    # with the same seed reproduces the same picks and applies each style once
    out = client.post("/api/png-meta", content=png_bytes).json()["meta"]
    assert out["prompt"] == doc["prompt"]
    assert out["styles"][0]["name"] == "Cinematic"


def test_generate_skips_deleted_style(client):
    _seed_csv(client)
    client.post("/api/styles/delete", json={"name": "Cinematic"})
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "a frog", "width": 64, "height": 64, "steps": 2, "seed": 7,
            "styles": ["Cinematic", "Negs"],
        })
        assert r.status_code == 200
        _wait_thumb(client, ws)
    prompt, negative = client.backend.requests[-1]
    assert prompt == "a frog"  # deleted style skipped
    assert negative == "digital art, cartoon"


def _forge_png(client, prompt, negative, w=16, h=12) -> bytes:
    """A Forge/A1111 PNG: the legacy TEXT parameters format with the fully
    EXPANDED prompt as the meta prompt and no dedicated style list (that is
    what Forge writes)."""
    from imagagen import metadata

    lines = [prompt]
    if negative:
        lines.append(f"Negative prompt: {negative}")
    lines.append(
        f"Steps: 24, Sampler: DPM++ 2M SDE, Scheduler: Polyexponential, "
        f"CFG scale: 7.5, Seed: 1261832509, Size: {w}x{h}, "
        "Model: some_model, Model hash: abc123, Version: f2.0.1"
    )
    buf = io.BytesIO()
    img, info = metadata.attach_metadata(
        Image.new("RGB", (w, h), (5, 5, 5)), "\n".join(lines))
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def test_png_meta_restores_forge_styles(client):
    _seed_csv(client)
    # what Forge stored: base "a frog"/"ugly" with [Negs, Dunes, Cinematic]
    # applied, i.e. this exact expanded prompt and negative
    expanded_prompt = "cinematic film still a frog, in the dunes, white sand . moody"
    expanded_negative = "ugly, digital art, cartoon"
    data = _forge_png(client, expanded_prompt, expanded_negative)
    assert b"Styles:" not in data  # genuinely foreign metadata

    r = client.post("/api/png-meta", content=data)
    m = r.json()["meta"]
    # the styles are resolved out of the expanded prompt, and the prompts
    # shown are the original (unapplied) ones
    assert [s["name"] for s in m["styles"]] == ["Negs", "Dunes", "Cinematic"]
    assert m["prompt"] == "a frog"
    assert m["negative_prompt"] == "ugly"


def test_png_meta_extracts_prompt_loras(client):
    _seed_csv(client)
    # Forge baked the LoRAs into the prompt text (no Lora: meta lines) and the
    # base prompt has no styles: the loras must be pulled out for the normal
    # LoRA logic and the prompt reduced to the plain base
    expanded = (
        "photo of a fabulous christmas tree, sparkling christmas lights, "
        "<lora:EnvyZoomSliderXL1.0:-2.0>,<lora:DMD2fp32XL1.0:0.7>"
    )
    data = _forge_png(client, expanded, "")
    m = client.post("/api/png-meta", content=data).json()["meta"]
    assert m["prompt"] == "photo of a fabulous christmas tree, sparkling christmas lights"
    assert m["loras"] == ["EnvyZoomSliderXL1.0@-2", "DMD2fp32XL1.0@0.7"]
    assert "styles" not in m  # nothing style-like to restore


def test_png_meta_forge_unknown_styles_untouched(client):
    _seed_csv(client)
    # expanded by styles that are NOT in the CSV: nothing matches, so the
    # expanded prompt is left as-is (nothing to restore)
    data = _forge_png(client, "a totally alien prompt", "some negative")
    m = client.post("/api/png-meta", content=data).json()["meta"]
    assert "styles" not in m
    assert m["prompt"] == "a totally alien prompt"
    assert m["negative_prompt"] == "some negative"


def test_generate_no_styles_has_no_styles_key(client):
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "plain", "negative_prompt": "n",
            "width": 64, "height": 64, "steps": 2, "seed": 7,
        })
        assert r.status_code == 200
        _wait_thumb(client, ws)
    png = Image.open(io.BytesIO(client.get("/api/thumb/1/0.png").content))
    assert "styles" not in json.loads(png.info["parameters"])


def test_png_meta_resolves_lora_names_to_subfolders(client):
    """A Forge image names its LoRAs verbatim; when a LoRA sits in a
    subfolder the name must be resolved to the discovered relative name
    (the Forge hash covers the display-name case, where the token's name
    differs from the file's basename)."""
    import hashlib

    from imagagen import metadata

    (client.root / "loras" / "sdxl" / "sub").mkdir(parents=True)
    (client.root / "loras" / "sdxl" / "dup").mkdir()
    (client.root / "loras" / "sdxl" / "sub" / "Deep.safetensors").touch()
    # same basename in a second folder: the hash cannot tell them apart,
    # so the first in registry (sorted discovery) order must be picked
    (client.root / "loras" / "sdxl" / "sub" / "Deep2.safetensors").touch()
    (client.root / "loras" / "sdxl" / "dup" / "Deep2.safetensors").touch()
    (client.root / "loras" / "sdxl" / "Xylora.safetensors").touch()

    buf = io.BytesIO()
    params = (
        "a cat, <lora:Deep:0.8>, <lora:Deep2:0.5>, <lora:Xy Lora:1.0>\n"
        "Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 16x12, "
        "Model: some_model, Model hash: abc123, "
        f'Lora hashes: "Deep: '
        f'{hashlib.sha256(b"Deep.safetensors").hexdigest()[:12]}, '
        f'Xy Lora: {hashlib.sha256(b"Xylora.safetensors").hexdigest()[:12]}", '
        "Version: f2.0.1"
    )
    img, info = metadata.attach_metadata(
        Image.new("RGB", (16, 12), (5, 5, 5)), params
    )
    img.save(buf, format="PNG", pnginfo=info)
    m = client.post("/api/png-meta", content=buf.getvalue()).json()["meta"]
    # subfolder LoRA by unique basename, duplicate by registry order
    # (dup/ sorts before sub/), display-named one by hash
    assert m["loras"] == ["sub/Deep@0.8", "dup/Deep2@0.5", "Xylora@1"]
    assert m["prompt"] == "a cat"


def test_generate_records_disabled_styles(client):
    """Disabled styles are recorded in the Styles metadata (enabled=false)
    but are NOT applied to the prompt."""
    _seed_csv(client)
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "a frog",
            "negative_prompt": "ugly",
            "width": 64, "height": 64, "steps": 2, "seed": 7,
            "styles": ["Cinematic"],
            "disabled_styles": ["Negs"],
        })
        assert r.status_code == 200
        _wait_thumb(client, ws)
    # only the enabled style touched the prompt
    prompt, negative = client.backend.requests[-1]
    assert prompt == "cinematic film still a frog . moody"
    assert negative == "ugly"
    png = Image.open(io.BytesIO(client.get("/api/thumb/1/0.png").content))
    styles = json.loads(png.info["parameters"])["styles"]
    assert styles == [
        {"name": "Cinematic", "prompt": "cinematic film still {prompt} . moody",
         "negative_prompt": "", "enabled": True},
        {"name": "Negs", "prompt": "", "negative_prompt": "digital art, cartoon",
         "enabled": False},
    ]
    # ui-state round-trip
    r = client.post("/api/ui-state", json={
        "styles": ["Cinematic"], "disabled_styles": ["Negs"],
    })
    assert r.status_code == 200
    st = client.get("/api/ui-state").json()["state"]
    assert st["styles"] == ["Cinematic"]
    assert st["disabled_styles"] == ["Negs"]
