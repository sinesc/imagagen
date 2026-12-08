"""Ratings (0-3 stars) over the API: checkpoints and LoRAs.

Checkpoint ratings live in user/checkpoint-ratings.json keyed by the model id,
so every model configuration of one checkpoint reports the same value (and a
checkpoint keeps its rating when its configurations are renamed or deleted).
LoRA ratings live in the settings .json next to the .safetensors and travel
with /api/loras' `settings` payload.
"""

import json

import pytest
from starlette.testclient import TestClient

from imagagen.app import create_app
from imagagen.backends import MockBackend
from imagagen.config import Config

MOCK_ID = "mock/mock.safetensors"


@pytest.fixture
def client(tmp_path):
    config = Config(root=tmp_path)
    d = config.loras_dir / "sdxl"
    d.mkdir(parents=True)
    (d / "alpha.safetensors").write_bytes(b"")
    (d / "alpha.json").write_text(json.dumps({"description": "d", "sd version": "SDXL"}))
    with TestClient(create_app(config=config, backend=MockBackend())) as c:
        yield c, tmp_path


def _models(client):
    return client.get("/api/models").json()["models"]


def _ratings_file(tmp_path):
    return tmp_path / "user" / "checkpoint-ratings.json"


# ---------------- checkpoints ----------------


def test_entries_start_unrated(client):
    client, _ = client
    assert [e["rating"] for e in _models(client)] == [0]


def test_rating_a_default_entry_is_stored_per_checkpoint(client):
    client, tmp_path = client
    r = client.post("/api/model-configs", json={
        "id": MOCK_ID, "name": "Mock Model", "model": MOCK_ID, "rating": 3})
    assert r.status_code == 200, r.text
    # saving the dialog materializes the default entry into a file config,
    # exactly as any other edit in that dialog does - but the rating itself
    # lives in the ratings file, not in the configuration
    cfg = json.loads((tmp_path / "user" / "model-configs" / "mock-model.json").read_text())
    assert "rating" not in cfg
    assert json.loads(_ratings_file(tmp_path).read_text()) == {MOCK_ID: 3}
    assert _models(client)[0]["rating"] == 3


def test_all_configurations_of_a_checkpoint_share_the_rating(client):
    client, _ = client
    base = client.post("/api/model-configs", json={
        "id": MOCK_ID, "name": "Mock Model", "model": MOCK_ID, "rating": 2})
    assert base.status_code == 200, base.text
    for name in ("Mock tuned", "Mock variant"):
        r = client.post("/api/model-configs/create",
                        json={"name": name, "based_on": base.json()["id"]})
        assert r.status_code == 200, r.text
    # three file configurations of one checkpoint, all reporting the rating
    assert [e["rating"] for e in _models(client)] == [2, 2, 2]


def test_config_save_without_a_rating_leaves_it_untouched(client):
    client, tmp_path = client
    client.post("/api/model-configs", json={
        "id": MOCK_ID, "name": "Mock Model", "model": MOCK_ID, "rating": 1})
    # a plain config save (no rating key at all) must not clear the rating
    r = client.post("/api/model-configs", json={
        "name": "Mock Model", "model": MOCK_ID, "t2i": {"cfg": 5.0}})
    assert r.status_code == 200, r.text
    assert _models(client)[0]["rating"] == 1
    # the rating never lands in the configuration file
    cfg = json.loads((tmp_path / "user" / "model-configs" / "mock-model.json").read_text())
    assert "rating" not in cfg
    assert cfg["t2i"]["cfg"] == 5.0


def test_rating_zero_clears_the_entry(client):
    client, tmp_path = client
    client.post("/api/model-configs", json={
        "id": MOCK_ID, "name": "Mock Model", "model": MOCK_ID, "rating": 3})
    client.post("/api/model-configs", json={
        "name": "Mock Model", "model": MOCK_ID, "rating": 0})
    assert _models(client)[0]["rating"] == 0
    assert json.loads(_ratings_file(tmp_path).read_text()) == {}


def test_out_of_range_rating_is_rejected(client):
    client, _ = client
    for bad in (4, -1):
        assert client.post("/api/model-configs", json={
            "id": MOCK_ID, "name": "Mock Model", "model": MOCK_ID,
            "rating": bad}).status_code == 422


# ---------------- LoRAs ----------------


def test_loras_endpoint_reports_the_rating(client):
    client, _ = client
    settings = client.get("/api/loras?family=sdxl").json()["settings"]
    assert settings["alpha"]["rating"] == 0  # a Forge file without the key


def test_lora_settings_save_writes_the_rating(client):
    client, tmp_path = client
    r = client.post("/api/loras/settings", json={
        "name": "alpha", "description": "d", "preferred_weight": 0.8,
        "activation_text": "", "optional_activation_text": "",
        "negative_text": "", "notes": "", "rating": 2})
    assert r.status_code == 200, r.text
    assert r.json()["settings"]["rating"] == 2
    data = json.loads((tmp_path / "loras" / "sdxl" / "alpha.json").read_text())
    assert data["rating"] == 2
    # Forge's keys survive (unknown fields are preserved)
    assert data["sd version"] == "SDXL"


def test_lora_settings_save_without_a_rating_keeps_the_stored_one(client):
    client, tmp_path = client
    client.post("/api/loras/settings", json={"name": "alpha", "rating": 3})
    r = client.post("/api/loras/settings", json={"name": "alpha",
                                                 "description": "edited"})
    assert r.status_code == 200, r.text
    assert r.json()["settings"]["rating"] == 3
    assert r.json()["settings"]["description"] == "edited"


def test_lora_rating_out_of_range_is_rejected(client):
    client, _ = client
    assert client.post("/api/loras/settings",
                       json={"name": "alpha", "rating": 4}).status_code == 422
