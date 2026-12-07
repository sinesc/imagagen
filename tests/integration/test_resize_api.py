"""Resize API: POST /api/resize creates a new entity with the requested
size, aspect-preserving scaling and optional fill. Uses pure PIL/numpy so
no GPU/model weights are needed."""

import io

import numpy as np
from PIL import Image, PngImagePlugin
from starlette.testclient import TestClient

from imagagen.app import create_app
from imagagen.backends import MockBackend
from imagagen.config import Config


def _client(tmp_path):
    return TestClient(create_app(config=Config(root=tmp_path),
                                 backend=MockBackend()))


def _png_bytes(w=200, h=150, color=(10, 120, 240),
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


def test_resize_cover_creates_exact_size_entity(tmp_path):
    with _client(tmp_path) as c:
        _set_canvas(c, _png_bytes())
        r = c.post("/api/resize", json={"width": 512, "height": 512,
                                         "scaling": "cover"})
        assert r.status_code == 200
        body = r.json()
        assert body["width"] == 512
        assert body["height"] == 512
        prev_id, eid = body["prev_image_id"], body["resize_image_id"]
        assert prev_id == "upload:0"
        assert eid == "resize:0"

        r = c.get("/api/canvas/image.png", params={"id": eid})
        assert r.status_code == 200
        assert Image.open(io.BytesIO(r.content)).size == (512, 512)


def test_resize_fit_fills_with_color_and_carries_mask(tmp_path):
    with _client(tmp_path) as c:
        # 200x150 source, bright red, with a mask block at top-left
        img_arr = np.full((150, 200, 3), (200, 50, 50), dtype=np.uint8)
        _set_canvas(c, _png_bytes(w=200, h=150, color=(200, 50, 50)))
        mask = np.zeros((150, 200), np.uint8)
        mask[0:10, 0:10] = 255
        img_buf = io.BytesIO()
        Image.fromarray(img_arr).save(img_buf, format="PNG")
        mask_buf = io.BytesIO()
        Image.fromarray(mask, mode="L").save(mask_buf, format="PNG")
        r = c.post("/api/canvas/sync",
                   files={"image": ("c.png", img_buf.getvalue(), "image/png"),
                          "mask": ("m.png", mask_buf.getvalue(), "image/png")})
        assert r.status_code == 200

        r = c.post("/api/resize", json={"width": 400, "height": 300,
                                         "scaling": "fit",
                                         "color": "#112233"})
        assert r.status_code == 200
        body = r.json()
        assert (body["width"], body["height"]) == (400, 300)
        eid = body["resize_image_id"]

        img = Image.open(io.BytesIO(
            c.get("/api/canvas/image.png", params={"id": eid}).content))
        assert img.size == (400, 300)
        arr = np.asarray(img)
        # fit mode: source fits entirely, aspect 200:150 -> 400:300 fills
        # the whole target, so no bars should appear
        assert arr[0, 0].tolist() == [200, 50, 50]

        # mask scaled to the new size
        m = np.asarray(Image.open(io.BytesIO(
            c.get("/api/mask.png").content)).convert("L"))
        assert m.shape == (300, 400)
        assert m[5, 5] > 0 and m[40, 40] == 0


def test_resize_fit_letterbox_fills_with_color(tmp_path):
    with _client(tmp_path) as c:
        # wide source 200x100 inside a tall 200x300 target -> top/bottom bars
        _set_canvas(c, _png_bytes(w=200, h=100, color=(10, 20, 30)))

        r = c.post("/api/resize", json={"width": 200, "height": 300,
                                         "scaling": "fit",
                                         "color": "#aabbcc"})
        assert r.status_code == 200
        eid = r.json()["resize_image_id"]

        img = Image.open(io.BytesIO(
            c.get("/api/canvas/image.png", params={"id": eid}).content))
        arr = np.asarray(img)
        # fill color at the top bar
        assert arr[0, 100].tolist() == [0xaa, 0xbb, 0xcc]
        # source color in the middle
        assert arr[150, 100].tolist() == [10, 20, 30]


def test_resize_fit_auto_color_averages_non_touching_edges(tmp_path):
    with _client(tmp_path) as c:
        # wide source: top edge green, bottom edge blue, left/right red.
        # Target is wider -> source fits height -> left/right bars.
        # Auto should average the left/right source edges (both red).
        arr = np.zeros((100, 200, 3), dtype=np.uint8)
        arr[:, :, 0] = 200          # left/right red
        arr[0, :, 1] = 100          # top green
        arr[-1, :, 2] = 100         # bottom blue
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        r = c.post("/api/canvas/upload", content=buf.getvalue())
        assert r.status_code == 200

        r = c.post("/api/resize", json={"width": 400, "height": 200,
                                         "scaling": "fit",
                                         "auto_color": True})
        assert r.status_code == 200
        eid = r.json()["resize_image_id"]
        img = Image.open(io.BytesIO(
            c.get("/api/canvas/image.png", params={"id": eid}).content))
        out = np.asarray(img)
        # left bar should be the average of left/right edges = red
        assert out[100, 0].tolist() == [200, 0, 0]


def test_resize_fit_offset_shifts_image(tmp_path):
    with _client(tmp_path) as c:
        # tall source 100x200 inside wide target 300x200 -> left/right bars
        _set_canvas(c, _png_bytes(w=100, h=200, color=(50, 60, 70)))

        r = c.post("/api/resize", json={"width": 300, "height": 200,
                                         "scaling": "fit",
                                         "color": "#000000",
                                         "offset": 100})
        assert r.status_code == 200
        eid = r.json()["resize_image_id"]
        img = Image.open(io.BytesIO(
            c.get("/api/canvas/image.png", params={"id": eid}).content))
        arr = np.asarray(img)
        # source fits height -> scaled to 100x200, slack_x=200;
        # offset +100 -> flush right, source column at x=200..299
        assert arr[100, 250].tolist() == [50, 60, 70]
        # left bar is fill
        assert arr[100, 50].tolist() == [0, 0, 0]


def test_resize_metadata_carry_over(tmp_path):
    with _client(tmp_path) as c:
        _set_canvas(c, _png_bytes(chunks={"parameters": "a test prompt"}))
        r = c.post("/api/resize", json={"width": 128, "height": 128,
                                         "scaling": "cover"})
        assert r.status_code == 200
        eid = r.json()["resize_image_id"]
        img = Image.open(io.BytesIO(
            c.get("/api/canvas/image.png", params={"id": eid}).content))
        assert img.info.get("parameters") == "a test prompt"


def test_resize_empty_canvas_returns_error(tmp_path):
    with _client(tmp_path) as c:
        r = c.post("/api/resize", json={"width": 128, "height": 128,
                                         "scaling": "cover"})
        assert r.status_code == 400
        assert "empty" in r.json()["error"]


def test_resize_invalid_scaling_returns_error(tmp_path):
    with _client(tmp_path) as c:
        _set_canvas(c, _png_bytes())
        r = c.post("/api/resize", json={"width": 128, "height": 128,
                                         "scaling": "stretch"})
        assert r.status_code == 422
