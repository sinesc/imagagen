"""Adjust API: POST /api/adjust colour-adjusts the canvas image into a new
entity, keeping size and mask, and pins the source as a restorable thumbnail.
Pure numpy/PIL, so no GPU or model weights are needed."""

import io

import numpy as np
from PIL import Image, PngImagePlugin
from starlette.testclient import TestClient

from imagagen.adjust import adjust_array
from imagagen.app import create_app
from imagagen.backends import MockBackend
from imagagen.config import Config


def _client(tmp_path):
    return TestClient(create_app(config=Config(root=tmp_path),
                                 backend=MockBackend()))


def _png_bytes(w=200, h=150, color=(20, 30, 40),
               chunks: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (w, h), color)
    if chunks:
        info = PngImagePlugin.PngInfo()
        for k, v in chunks.items():
            info.add_text(k, v)
        img.save(buf, format="PNG", pnginfo=info)
    else:
        img.save(buf, format="PNG")
    return buf.getvalue()


def _set_canvas(c, data=None):
    r = c.post("/api/canvas/upload", content=data or _png_bytes())
    assert r.status_code == 200


def _sync_mask(c, mask: np.ndarray):
    buf = io.BytesIO()
    Image.fromarray(mask, mode="L").save(buf, format="PNG")
    img_buf = io.BytesIO()
    Image.fromarray(np.zeros((mask.shape[0], mask.shape[1], 3), np.uint8)
                    ).save(img_buf, format="PNG")
    r = c.post("/api/canvas/sync",
               files={"image": ("c.png", img_buf.getvalue(), "image/png"),
                      "mask": ("m.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200


def _entity(c, eid) -> Image.Image:
    r = c.get("/api/canvas/image.png", params={"id": eid})
    assert r.status_code == 200
    return Image.open(io.BytesIO(r.content))


def test_adjust_creates_entity_with_same_size(tmp_path):
    with _client(tmp_path) as c:
        _set_canvas(c, _png_bytes())
        r = c.post("/api/adjust", json={"brightness": 2.0})
        assert r.status_code == 200
        body = r.json()
        assert (body["width"], body["height"]) == (200, 150)
        assert body["prev_image_id"] == "upload:0"
        assert body["adjust_image_id"] == "adjust:0"

        out = np.asarray(_entity(c, body["adjust_image_id"]))
        assert out.shape == (150, 200, 3)
        assert out[0, 0].tolist() == [40, 60, 80]
        # the source entity is untouched and still served
        src = np.asarray(_entity(c, body["prev_image_id"]))
        assert src[0, 0].tolist() == [20, 30, 40]
        # ... and it is the CURRENT canvas only AFTER the adjust
        cur = np.asarray(Image.open(io.BytesIO(
            c.get("/api/canvas.png").content)))
        assert cur[0, 0].tolist() == [40, 60, 80]


def test_adjust_matches_adjust_array(tmp_path):
    with _client(tmp_path) as c:
        arr = np.random.default_rng(7).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        _set_canvas(c, buf.getvalue())

        body = {"brightness": 1.4, "contrast": 0.7, "saturation": 0.2,
                "temperature": 60.0}
        r = c.post("/api/adjust", json=body)
        assert r.status_code == 200
        out = np.asarray(_entity(c, r.json()["adjust_image_id"]))
        assert np.array_equal(out, adjust_array(arr, **body))


def test_adjust_carries_mask_unchanged(tmp_path):
    with _client(tmp_path) as c:
        _set_canvas(c, _png_bytes())
        mask = np.zeros((150, 200), np.uint8)
        mask[10:40, 20:60] = 255
        _sync_mask(c, mask)

        r = c.post("/api/adjust", json={"saturation": 0.0})
        assert r.status_code == 200
        after = np.asarray(Image.open(io.BytesIO(
            c.get("/api/mask.png").content)).convert("L"))
        assert after.shape == (150, 200)
        assert after[25, 30] == 255 and after[100, 100] == 0


def test_adjust_copies_source_chunks(tmp_path):
    with _client(tmp_path) as c:
        _set_canvas(c, _png_bytes(chunks={"parameters": "a test prompt"}))
        r = c.post("/api/adjust", json={"contrast": 1.5})
        assert r.status_code == 200
        img = _entity(c, r.json()["adjust_image_id"])
        assert img.info.get("parameters") == "a test prompt"


def test_adjust_counters_increment(tmp_path):
    with _client(tmp_path) as c:
        _set_canvas(c, _png_bytes())
        assert c.post("/api/adjust", json={}).json()["adjust_image_id"] == "adjust:0"
        assert c.post("/api/adjust", json={}).json()["adjust_image_id"] == "adjust:1"


def test_adjust_empty_canvas_is_400(tmp_path):
    with _client(tmp_path) as c:
        assert c.post("/api/adjust", json={"brightness": 1.5}).status_code == 400


def test_adjust_rejects_out_of_range_values(tmp_path):
    with _client(tmp_path) as c:
        _set_canvas(c, _png_bytes())
        for body in ({"brightness": 3.0}, {"brightness": 0.2},
                     {"contrast": 0.1}, {"saturation": 2.5},
                     {"temperature": 150.0}):
            assert c.post("/api/adjust", json=body).status_code == 422, body
        # neutral defaults are accepted
        assert c.post("/api/adjust", json={}).status_code == 200
