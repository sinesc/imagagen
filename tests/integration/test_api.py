"""End-to-end API tests using the MockBackend (no GPU needed).

Exercises the full Phase 1 flow: generate -> job -> WS events -> thumbnails
-> canvas auto-set -> save, plus interrupt semantics.
"""

import re
import time

import numpy as np
import pytest
from starlette.testclient import TestClient

from imagagen.app import create_app
from imagagen.backends import MockBackend
from imagagen.config import Config


@pytest.fixture
def client(tmp_path, monkeypatch):
    # small delay per step so interrupt-mid-flight is testable
    backend = MockBackend(steps_delay=0.02)
    app = create_app(config=Config(root=tmp_path), backend=backend)
    with TestClient(app) as c:
        yield c


def _wait_for(client, ws, want: str, timeout: float = 10.0) -> dict:
    """Consume WS events (which also arrive as they are produced) until one
    with the given type is found."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            msg = ws.receive_json(mode="text")
        except Exception:
            # socket closed: nothing more is coming
            break
        if msg.get("type") == want:
            return msg
        if time.time() > deadline:
            break
    raise TimeoutError(f"no {want!r} event within {timeout}s")


def test_health_and_dirs(client, tmp_path):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    for d in ("models", "models/segmentation", "loras", "user", "user/brushes",
              "user/wildcards", "user/presets", "user/model-configs", "output"):
        assert (tmp_path / d).is_dir(), d


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "imagagen" in r.text


def test_ui_config_endpoint(client):
    r = client.get("/api/ui-config")
    assert r.status_code == 200
    assert r.json() == {"mask_overlay_opacity": 0.9}


def test_ui_config_from_ini(tmp_path):
    ini = tmp_path / "user" / "imagagen.ini"
    ini.parent.mkdir(parents=True, exist_ok=True)
    ini.write_text("[imagagen]\nmask-overlay-opacity = 0.5\n")
    from imagagen.config import load_config

    backend = MockBackend(steps_delay=0.02)
    app = create_app(config=load_config(tmp_path), backend=backend)
    with TestClient(app) as c:
        assert c.get("/api/ui-config").json() == {
            "mask_overlay_opacity": 0.5
        }


def test_models_endpoint(client):
    # the model selector lists configurations (Phase 4); with no files in
    # model-configs/ that is just the in-memory default of the mock model
    body = client.get("/api/models").json()
    # family rides along (derived from the model) so the UI can decide which
    # family-specific controls to show without a second fetch; rating is the
    # checkpoint's 0-3 rating (0 = unrated, see imagagen.ratings)
    assert body["models"] == [{
        "id": "mock/mock.safetensors",
        "name": "Mock Model",
        "model_id": "mock/mock.safetensors",
        "family": "sdxl",
        "rating": 0,
        "distilled": True,
        "turbo": False,  # Krea 2 only (inert here, key always present)
        "t2i": {"sampler": None, "scheduler": None, "steps": None, "cfg": None,
                "sag": False, "sag_scale": 0.5, "sag_blur_sigma": 2.0,
                "sag_threshold": 1.0,
                "soft": True, "soft_mask_blend_power": 1.0,
                "soft_mask_blend_scale": 0.5,
                "soft_inpaint_detail_preservation": 4.0,
                "soft_composite_mask_influence": 0.0,
                "soft_composite_difference_threshold": 0.5,
                "soft_composite_difference_contrast": 2.0, "loras": []},
        "i2i": {"sampler": None, "scheduler": None, "steps": None, "cfg": None,
                "sag": False, "sag_scale": 0.5, "sag_blur_sigma": 2.0,
                "sag_threshold": 1.0,
                "soft": True, "soft_mask_blend_power": 1.0,
                "soft_mask_blend_scale": 0.5,
                "soft_inpaint_detail_preservation": 4.0,
                "soft_composite_mask_influence": 0.0,
                "soft_composite_difference_threshold": 0.5,
                "soft_composite_difference_contrast": 2.0, "loras": []},
        "is_default": True,
    }]
    assert body["current"] == "mock/mock.safetensors"


def test_generate_single_and_save(client, tmp_path):
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "Photo of a turtle", "width": 64, "height": 64,
            "steps": 4, "seed": 123,
        })
        job_id = r.json()["job_id"]
        assert isinstance(job_id, int)
        # the client uses server_id to invalidate its finished-job
        # bookkeeping after a server restart (job ids restart at 1) and
        # done to keep the button from flipping for an already-settled job
        assert isinstance(r.json()["server_id"], str)
        assert r.json()["server_id"]
        assert isinstance(r.json()["done"], bool)

        # thumbnail appears, then job done
        done = _wait_for(client, ws, "done")
        assert done["job"] == job_id

        # first image was auto-set onto the canvas
        canvas = client.get("/api/canvas.png")
        assert canvas.status_code == 200

        # thumbnail is retrievable and carries metadata
        thumb = client.get(f"/api/thumb/{job_id}/0.png")
        assert thumb.status_code == 200
        assert b"parameters" in thumb.content

        # save with the same prompt -> numbered output
        r = client.post("/api/save", json={"prompt": "Photo of a turtle"})
        assert r.json()["path"] == "1-photo-of-a-turtle.png"
        assert (tmp_path / "output" / "1-photo-of-a-turtle.png").is_file()


def test_save_names_file_after_generated_prompt_not_current_prompt(
    client, tmp_path
):
    """The output file name comes from the prompt embedded in the image's
    metadata (the prompt used at generation time), not the UI's current
    prompt, which may have been edited since."""
    with client.websocket_connect("/api/ws") as ws:
        client.post("/api/generate", json={
            "prompt": "Photo of a turtle", "width": 64, "height": 64,
            "steps": 2, "seed": 1,
        })
        _wait_for(client, ws, "done")
    r = client.post("/api/save", json={"prompt": "completely different"})
    assert r.json()["path"] == "1-photo-of-a-turtle.png"
    assert (tmp_path / "output" / "1-photo-of-a-turtle.png").is_file()


def _generate(client, ws, prompt="Photo of a turtle", **kw):
    body = {"prompt": prompt, "width": 64, "height": 64, "steps": 2, "seed": 7}
    body.update(kw)
    client.post("/api/generate", json=body)
    _wait_for(client, ws, "done")


def test_save_json_sidecar(client, tmp_path):
    """save_json writes the generation parameters as a numbered .json file
    instead of the PNG (SHIFT+click on the save button)."""
    import json

    with client.websocket_connect("/api/ws") as ws:
        _generate(client, ws)
        r = client.post("/api/save", json={
            "prompt": "Photo of a turtle", "save_json": True,
        })
    assert r.status_code == 200
    assert r.json()["path"] == "1-photo-of-a-turtle.json"
    out = tmp_path / "output" / "1-photo-of-a-turtle.json"
    assert out.is_file()
    meta = json.loads(out.read_text(encoding="utf-8"))
    assert meta["prompt"] == "Photo of a turtle"
    assert meta["seed"] == 7
    assert meta["format"] == "imagagen"
    # the image itself was NOT written
    assert not (tmp_path / "output" / "1-photo-of-a-turtle.png").exists()
    # numbering counts .json files too (the canvas still shows the FIRST
    # image - results only auto-set an empty canvas - so the name comes
    # from that entity's prompt)
    with client.websocket_connect("/api/ws") as ws:
        _generate(client, ws, prompt="second")
        r = client.post("/api/save", json={"prompt": "x", "save_json": True})
    assert r.json()["path"] == "2-photo-of-a-turtle.json"


def test_save_json_without_metadata(client, tmp_path):
    """An uploaded image without generation metadata cannot be saved as
    JSON (there is nothing to write)."""
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, format="PNG")
    r = client.post("/api/canvas/upload", content=buf.getvalue())
    assert r.status_code == 200
    r = client.post("/api/save", json={"prompt": "x", "save_json": True})
    assert r.status_code == 400
    assert "metadata" in r.json()["error"]


def test_save_params_ui_snapshot(client, tmp_path):
    """/api/save-params writes the CURRENT UI settings as a .json file
    (no generation, no canvas metadata needed): the "model default"
    sentinels resolve to concrete backend built-ins and a random seed is
    drawn for seed == -1."""
    import json

    r = client.post("/api/save-params", json={
        "prompt": "ui snapshot", "negative_prompt": "bad",
        "width": 64, "height": 64, "steps": -1, "cfg": -1, "seed": -1,
    })
    assert r.status_code == 200
    assert r.json()["path"] == "1-ui-snapshot.json"
    out = tmp_path / "output" / "1-ui-snapshot.json"
    assert out.is_file()
    meta = json.loads(out.read_text(encoding="utf-8"))
    assert meta["format"] == "imagagen"
    assert meta["prompt"] == "ui snapshot"
    assert meta["negative_prompt"] == "bad"
    # concrete values, never the -1/null sentinels (MockBackend mirrors
    # the SDXL built-ins)
    assert meta["steps"] == 20
    assert meta["cfg"] == 7.0
    assert meta["seed"] != -1
    assert meta["sampler"] == "Euler a"
    assert meta["scheduler"] == "Karras"
    assert meta["model_family"] == "sdxl"
    assert meta["model_config"]
    # the image itself was NOT written
    assert not (tmp_path / "output" / "1-ui-snapshot.png").exists()


def test_save_params_matches_sidecar(client, tmp_path):
    """The UI snapshot and the SHIFT+click sidecar of the SAME settings
    produce identical JSON (the mock backend's display name/hash are
    fake, so those two keys are excluded)."""
    import json

    body = {"prompt": "parity", "negative_prompt": "neg", "width": 64,
            "height": 64, "steps": 2, "cfg": 5.0, "seed": 7}
    with client.websocket_connect("/api/ws") as ws:
        _generate(client, ws, **body)
        r = client.post("/api/save", json={"prompt": "parity",
                                           "save_json": True})
    side = json.loads((tmp_path / "output" / r.json()["path"])
                      .read_text(encoding="utf-8"))
    r = client.post("/api/save-params", json=body)
    snap = json.loads((tmp_path / "output" / r.json()["path"])
                      .read_text(encoding="utf-8"))
    for m in (side, snap):
        m.pop("model")       # mock: "Mock Model" vs the registry name
        m.pop("model_hash")  # mock: no checkpoint file
    assert side == snap


def test_save_params_rejects_bad_request(client):
    """The same rejections as /api/generate (auto size without an inpaint
    mode, unknown model id)."""
    r = client.post("/api/save-params", json={"prompt": "x", "width": -1})
    assert r.status_code == 400
    assert "auto size" in r.json()["error"]
    r = client.post("/api/save-params", json={"prompt": "x",
                                              "model_id": "nope/nope"})
    assert r.status_code == 400


def test_png_meta_accepts_json_parameters(client):
    """A dropped .json parameters file is parsed by /api/png-meta with the
    same normalization as a PNG (config_id resolution for a known model)."""
    import json

    meta = {"format": "imagagen", "prompt": "json roundtrip",
            "negative_prompt": "bad", "steps": 2, "cfg": 7.0, "seed": 7,
            "width": 64, "height": 64, "model": "mock/mock.safetensors"}
    r = client.post("/api/png-meta", content=json.dumps(meta).encode())
    assert r.status_code == 200
    j = r.json()
    assert j["meta"]["prompt"] == "json roundtrip"
    assert j["meta"]["config_id"] == "mock/mock.safetensors"
    assert j["width"] == 64 and j["height"] == 64


def test_png_meta_rejects_invalid_json(client):
    r = client.post("/api/png-meta", content=b"{ not json")
    assert r.status_code == 400
    r = client.post("/api/png-meta", content=b"[1, 2]")
    assert r.status_code == 400


def test_generate_batch_seeds_and_completion_order(client, tmp_path):
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "batch", "width": 64, "height": 64, "steps": 2,
            "seed": 100, "batch_size": 3,
        })
        job_id = r.json()["job_id"]
        _wait_for(client, ws, "done")
        for i in range(3):
            thumb = client.get(f"/api/thumb/{job_id}/{i}.png")
            assert thumb.status_code == 200
        # seeds ascend from base — verify via metadata of each thumbnail
        from imagagen import metadata
        parsed_seeds = []
        for i in range(3):
            data = client.get(f"/api/thumb/{job_id}/{i}.png").content
            m = metadata.read_metadata(data)
            parsed_seeds.append(m["seed"])
        assert sorted(parsed_seeds) == [100, 101, 102]


def test_queue_restores_last_finished_job(client, tmp_path):
    """GET /api/queue lets the UI rebuild its thumbnail strip after a
    browser reload: the in-flight/last-finished job and its thumbnails."""
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "q", "width": 64, "height": 64, "steps": 2, "seed": 7,
        })
        job_id = r.json()["job_id"]
        _wait_for(client, ws, "done")

    body = client.get("/api/queue").json()
    # generate on an empty canvas: no source thumbnail, one result
    assert body["jobs"] == [{
        "id": job_id,
        "source": None,
        "results": [{"index": 0, "seed": 7,
                     "url": f"/api/thumb/{job_id}/0.png",
                     "image_id": f"job:{job_id}:0"}],
    }]
    # the auto-set first result is the entity currently on the canvas
    assert body["current"] == f"job:{job_id}:0"
    # the listed thumbnail is still retrievable
    assert client.get(f"/api/thumb/{job_id}/0.png").status_code == 200

    # a new submission drops the earlier job (its entities become
    # evictable), so only the newest job remains restorable
    with client.websocket_connect("/api/ws") as ws:
        r2 = client.post("/api/generate", json={
            "prompt": "q2", "width": 64, "height": 64, "steps": 2,
        })
        job_id2 = r2.json()["job_id"]
        _wait_for(client, ws, "done")
    body = client.get("/api/queue").json()
    assert [j["id"] for j in body["jobs"]] == [job_id2]
    # the second job ran on the canvas showing job 1's result: its source
    # thumbnail is that entity and carries its recorded seed (so the
    # seed-from-image button works for source thumbnails too)
    assert body["jobs"][0]["source"] == {
        "url": f"/api/thumb/{job_id2}/source.png",
        "image_id": f"job:{job_id}:0",
        "seed": 7,
    }


def test_pinned_thumbnail_survives_new_generation(client, tmp_path):
    """The UI's "Pin thumbnail" checkbox: a pinned result (and its
    thumbnail URL) survives the job drop a new generation performs, until
    it is unpinned."""
    import io

    from PIL import Image

    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "p1", "width": 64, "height": 64, "steps": 2, "seed": 11,
        })
        job_id = r.json()["job_id"]
        _wait_for(client, ws, "done")
    eid = f"job:{job_id}:0"
    assert client.post("/api/canvas/pin",
                       json={"id": eid, "pin": True}).json()["ok"]
    # pinned ids ride on /api/queue (page reload restores the strip)
    assert client.get("/api/queue").json()["pinned"] == [eid]
    # a new generation drops the earlier job: the pinned thumbnail and
    # image both stay alive
    with client.websocket_connect("/api/ws") as ws:
        r2 = client.post("/api/generate", json={
            "prompt": "p2", "width": 64, "height": 64, "steps": 2,
        })
        job_id2 = r2.json()["job_id"]
        _wait_for(client, ws, "done")
    assert client.get(f"/api/thumb/{job_id}/0.png").status_code == 200
    body = client.get("/api/queue").json()
    assert [j["id"] for j in body["jobs"]] == [job_id2]
    assert body["pinned"] == [eid]
    # the pinned image is still restorable onto the canvas
    assert client.post("/api/canvas/select", json={"id": eid}).json()["ok"]
    # unpin: once the image also leaves the canvas, the entity is
    # evictable and the thumbnail URL dies with the dropped job
    assert client.post("/api/canvas/pin",
                       json={"id": eid, "pin": False}).json()["ok"]
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(buf, format="PNG")
    client.post("/api/canvas/upload", content=buf.getvalue())
    with client.websocket_connect("/api/ws") as ws:
        client.post("/api/generate", json={
            "prompt": "p3", "width": 64, "height": 64, "steps": 2,
        })
        _wait_for(client, ws, "done")
    assert client.get(f"/api/thumb/{job_id}/0.png").status_code == 404
    assert client.get("/api/queue").json()["pinned"] == []


def test_pin_unknown_entity_400(client):
    r = client.post("/api/canvas/pin", json={"id": "nope", "pin": True})
    assert r.status_code == 400
    # unpinning an unknown (already evicted) entity is a no-op
    assert client.post("/api/canvas/pin",
                       json={"id": "nope", "pin": False}).json()["ok"]


def test_generate_missing_wildcard_rejected(client, tmp_path):
    # an unresolved wildcard is a submit-time error: a 400 with a message
    # (terminal + UI status line), and no job is queued
    r = client.post("/api/generate", json={
        "prompt": "a __nope__ day", "width": 64, "height": 64, "steps": 2,
    })
    assert r.status_code == 400
    assert "not found" in r.json()["error"]
    assert "job_id" not in r.json()


def test_generate_recursion_wildcard_rejected(client, tmp_path):
    (tmp_path / "user" / "wildcards").mkdir(parents=True, exist_ok=True)
    (tmp_path / "user" / "wildcards" / "loop.txt").write_text("spins __loop__", encoding="utf-8")
    r = client.post("/api/generate", json={
        "prompt": "a __loop__ day", "width": 64, "height": 64, "steps": 2,
    })
    assert r.status_code == 400
    assert "recursion" in r.json()["error"]


def test_generate_wildcard_resolved_in_metadata(client, tmp_path):
    from imagagen import metadata

    (tmp_path / "user" / "wildcards").mkdir(parents=True, exist_ok=True)
    (tmp_path / "user" / "wildcards" / "mood.txt").write_text("sunny\nstormy\n", encoding="utf-8")
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "a __mood__ day", "width": 64, "height": 64, "steps": 2,
            "seed": 5, "batch_size": 2,
        })
        job_id = r.json()["job_id"]
        assert isinstance(job_id, int)
        _wait_for(client, ws, "done")
        for i in range(2):
            m = metadata.read_metadata(client.get(f"/api/thumb/{job_id}/{i}.png").content)
            # the metadata stores the raw prompt with the wildcards resolved
            assert "__mood__" not in m["prompt"]
            assert m["prompt"] in ("a sunny day", "a stormy day")


def test_interrupt_drops_partial(client, tmp_path):
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "slow", "width": 64, "height": 64, "steps": 300, "seed": 1,
            "batch_size": 1,
        })
        job_id = r.json()["job_id"]
        # let it start running (steps_delay 0.02 * 300 = 6s total)
        _wait_for(client, ws, "progress", timeout=5)
        client.post("/api/interrupt", json={"job": job_id})
        ev = _wait_for(client, ws, "job_interrupted")
        assert ev["job"] == job_id
        time.sleep(0.3)
        # no thumbnail should exist
        assert client.get(f"/api/thumb/{job_id}/0.png").status_code == 404


def test_generate_reports_phase_and_completion_messages(client):
    # The UI's status texts come from the queue: "Encoding prompt…" while
    # the text encoder runs, "<verb> @ WxH…" while the transformer samples,
    # and the batch summary on the done event.
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "a turtle", "width": 64, "height": 80, "steps": 3,
            "seed": 1, "batch_size": 1,
        })
        job_id = r.json()["job_id"]
        phases, done = [], None
        deadline = time.time() + 15
        while done is None and time.time() < deadline:
            msg = ws.receive_json(mode="text")
            if msg.get("job") != job_id:
                continue
            if msg["type"] == "phase":
                phases.append(msg["message"])
            elif msg["type"] == "done":
                done = msg["message"]
        assert done is not None, "no done event within 15s"
        assert phases[0] == "Encoding prompt\u2026"
        assert "Generating @ 64x80\u2026" in phases
        assert re.fullmatch(r"Completed 1 images in \d+\.\ds", done)


def test_canvas_upload_replaces_current_image(client):
    """Uploads create a new image entity and evict the previous one —
    including any client edits that had been synced to it."""
    import io

    from PIL import Image

    img = np.full((8, 8, 3), 200, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    r = client.post("/api/canvas/upload", content=buf.getvalue(),
                    headers={"content-type": "image/png"})
    assert r.json()["ok"] is True
    data = client.get("/api/canvas.png").content
    assert Image.open(io.BytesIO(data)).size == (8, 8)

    # a client edit is synced onto the first image (pixel (4, 4) painted red)
    edited = img.copy()
    edited[4, 4] = (255, 0, 0)
    buf_i, buf_m = io.BytesIO(), io.BytesIO()
    Image.fromarray(edited).save(buf_i, format="PNG")
    Image.new("RGBA", (8, 8), (128, 128, 128, 0)).save(buf_m, format="PNG")
    r = client.post("/api/canvas/sync",
                    files={"image": ("canvas.png", buf_i.getvalue(), "image/png"),
                           "mask": ("mask.png", buf_m.getvalue(), "image/png")})
    assert r.json()["ok"] is True
    arr = np.asarray(Image.open(io.BytesIO(client.get("/api/canvas.png").content)))
    assert arr[4, 4, 0] == 255

    # upload a second image: a NEW entity, the first (and its edit) is evicted
    img2 = np.zeros((8, 8, 3), dtype=np.uint8)
    buf2 = io.BytesIO()
    Image.fromarray(img2).save(buf2, format="PNG")
    client.post("/api/canvas/upload", content=buf2.getvalue())
    arr = np.asarray(Image.open(io.BytesIO(client.get("/api/canvas.png").content)))
    assert arr[4, 4, 0] == 0  # the synced edit is gone with the evicted entity


def test_save_empty_canvas_rejected(client):
    r = client.post("/api/save", json={"prompt": "x"})
    assert r.json() == {"error": "canvas is empty"}


def test_generate_validation(client):
    r = client.post("/api/generate", json={"prompt": "x", "width": "abc"})
    assert r.status_code == 422


def test_loras_family_filter(client, tmp_path):
    # discovery scans loras/<family>/; the endpoint filters by the
    # selected model's family (no parameter: all families, as before)
    for family, name in (("sdxl", "FooXL"), ("flux", "Bar1.0")):
        d = tmp_path / "loras" / family
        d.mkdir(parents=True, exist_ok=True)
        (d / (name + ".safetensors")).touch()
    assert client.get("/api/loras").json()["loras"] == ["Bar1.0", "FooXL"]
    assert client.get("/api/loras?family=sdxl").json()["loras"] == ["FooXL"]
    assert client.get("/api/loras?family=flux").json()["loras"] == ["Bar1.0"]
    assert client.get("/api/loras?family=nope").json()["loras"] == []


def test_loras_endpoint_scans_the_tree_once(client, tmp_path, monkeypatch):
    """/api/loras must derive names, settings and by_family from ONE LoRA
    tree scan.

    Regression: all_settings used to resolve each LoRA's path through a
    fresh discovery, so the request rescanned loras/ once per LoRA --
    quadratic, i.e. seconds with ~400 LoRAs on disk. The UI awaits this
    endpoint while applying a preset that switches the model configuration,
    so that delay hid the new generation parameters for seconds.
    """
    from imagagen import models as model_module

    scans = []
    real_discover = model_module._discover_loras

    def counting_discover(*args, **kwargs):
        scans.append(args[1] if len(args) > 1 else kwargs.get("family"))
        return real_discover(*args, **kwargs)

    monkeypatch.setattr(model_module, "_discover_loras", counting_discover)
    for family, prefix, count in (("sdxl", "s", 3), ("flux", "f", 2)):
        d = tmp_path / "loras" / family
        d.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            (d / f"{prefix}{i}.safetensors").touch()
            (d / f"{prefix}{i}.json").write_text('{"description": "d"}')
    scans.clear()
    body = client.get("/api/loras?family=sdxl").json()
    assert body["loras"] == ["s0", "s1", "s2"]
    # settings and by_family stay unfiltered (a foreign-family row keeps its
    # description/preferred weight in the UI), but from the same scan
    assert len(body["settings"]) == 5
    assert body["by_family"] == {"sdxl": ["s0", "s1", "s2"],
                                 "flux": ["f0", "f1"]}
    assert len(scans) == 1, f"loras/ discovered {len(scans)} times"


def test_generate_ignores_foreign_family_loras(client, tmp_path):
    """A LoRA discovered under another family's dir does not match the
    selected model: it is IGNORED (kept out of the applied list, recorded
    as disabled in the metadata) instead of failing the job. Unknown names
    still travel to the backend (which reports "not found" there)."""
    from imagagen import metadata
    for family, name in (("sdxl", "FooXL"), ("flux", "Bar1.0")):
        d = tmp_path / "loras" / family
        d.mkdir(parents=True, exist_ok=True)
        (d / (name + ".safetensors")).touch()
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "family filter test", "width": 64, "height": 64,
            "steps": 2, "seed": 1,
            "loras": [("FooXL", 0.8), ("Bar1.0", 1.0), ("ghost", 0.5)],
        })
        assert r.status_code == 200
        job_id = r.json()["job_id"]
        _wait_for(client, ws, "done")
        m = metadata.read_metadata(
            client.get(f"/api/thumb/{job_id}/0.png").content)
        # the mock model is an SDXL stand-in: the flux LoRA is dropped, the
        # sdxl one AND the (undiscoverable) unknown name are kept
        assert m["loras"] == ["FooXL@0.8", "ghost@0.5"]
        assert m["disabled_loras"] == ["Bar1.0@1"]


def test_generate_records_disabled_loras(client):
    """Disabled LoRAs are recorded in the image metadata (for import) but
    are NOT applied — the backend only receives the enabled ones."""
    from imagagen import metadata
    with client.websocket_connect("/api/ws") as ws:
        r = client.post("/api/generate", json={
            "prompt": "lora test", "width": 64, "height": 64,
            "steps": 2, "seed": 1,
            "loras": [("alpha", 0.8)],
            "disabled_loras": [("beta", -0.3), ("gamma", 1.0)],
        })
        job_id = r.json()["job_id"]
        _wait_for(client, ws, "done")
        m = metadata.read_metadata(
            client.get(f"/api/thumb/{job_id}/0.png").content)
        assert m["loras"] == ["alpha@0.8"]
        assert m["disabled_loras"] == ["beta@-0.3", "gamma@1"]
    # ui-state round-trip
    r = client.post("/api/ui-state", json={
        "loras": [["alpha", 0.8]], "disabled_loras": [["beta", -0.3]],
    })
    assert r.status_code == 200
    st = client.get("/api/ui-state").json()["state"]
    assert st["disabled_loras"] == [["beta", -0.3]]


# ---------- prompt-change prefetch (imagagen.ini prefetch-text-encoder) --

def test_prefetch_text_encoder_enabled_by_default(client, tmp_path):
    # the feature is ON by default: the mock backend is "resident" and
    # MockBackend.encoding_cached is True (base default) -> cached
    r = client.post("/api/prefetch-text-encoder",
                    json={"model_id": "mock/mock.safetensors",
                          "prompt": "a dog"})
    assert r.status_code == 200
    assert r.json() == {"action": "cached"}


def test_prefetch_text_encoder_disabled_by_ini(tmp_path):
    from imagagen.config import load_config

    ini = tmp_path / "user" / "imagagen.ini"
    ini.parent.mkdir(parents=True, exist_ok=True)
    ini.write_text("[imagagen]\nprefetch-text-encoder = false\n")
    backend = MockBackend()
    app = create_app(config=load_config(tmp_path), backend=backend)
    with TestClient(app) as c:
        r = c.post("/api/prefetch-text-encoder",
                   json={"model_id": "mock/mock.safetensors",
                         "prompt": "a dog"})
        assert r.status_code == 200
        assert r.json() == {"action": "disabled"}


def test_prefetch_text_encoder_enabled(tmp_path):
    backend = MockBackend()
    app = create_app(config=Config(root=tmp_path, prefetch_text_encoder=True),
                     backend=backend)
    with TestClient(app) as c:
        # known model, MockBackend's encoding_cached is True (base default)
        r = c.post("/api/prefetch-text-encoder", json={
            "model_id": "mock/mock.safetensors", "prompt": "a dog"})
        assert r.json() == {"action": "cached"}
        # force path (wildcard prompt always misses): prepare_text_encode
        # (a mock no-op) runs and the backend was "resident"
        r = c.post("/api/prefetch-text-encoder", json={
            "model_id": "mock/mock.safetensors", "prompt": "__animals__ dog"})
        assert r.json() == {"action": "prepared"}
        # an unknown configuration id resolves to no model at all
        r = c.post("/api/prefetch-text-encoder",
                   json={"model_id": "nope/nope", "prompt": "x"})
        assert r.json() == {"action": "no-model"}
