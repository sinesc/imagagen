"""Tests for CheckpointRatings (user/checkpoint-ratings.json)."""

import json
from pathlib import Path

from imagagen.ratings import CheckpointRatings


def store(tmp_path: Path) -> CheckpointRatings:
    return CheckpointRatings(tmp_path / "user" / "checkpoint-ratings.json")


def test_unset_is_unrated(tmp_path):
    r = store(tmp_path)
    assert r.get("some/model") == 0
    assert r.all() == {}


def test_set_get_and_persist(tmp_path):
    r = store(tmp_path)
    r.set("sdxl/Juggernaut", 3)
    r.set("flux/dev", 1)
    assert r.get("sdxl/Juggernaut") == 3
    # a fresh instance reads the file (the store keeps no cache)
    assert store(tmp_path).get("flux/dev") == 1
    data = json.loads((tmp_path / "user" / "checkpoint-ratings.json").read_text())
    assert data == {"sdxl/Juggernaut": 3, "flux/dev": 1}


def test_unrating_removes_the_entry(tmp_path):
    r = store(tmp_path)
    r.set("a", 2)
    r.set("a", 0)
    assert r.get("a") == 0
    assert r.all() == {}
    # the file still exists and is valid JSON
    assert json.loads((tmp_path / "user" / "checkpoint-ratings.json").read_text()) == {}


def test_corrupt_file_reads_as_empty(tmp_path):
    p = tmp_path / "user" / "checkpoint-ratings.json"
    p.parent.mkdir(parents=True)
    p.write_text("not json")
    assert store(tmp_path).all() == {}
    p.write_text(json.dumps(["a", 1]))
    assert store(tmp_path).all() == {}


def test_junk_values_are_dropped_on_load(tmp_path):
    p = tmp_path / "user" / "checkpoint-ratings.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"a": 2, "b": 0, "c": 9, "d": "x", "e": None}))
    assert store(tmp_path).all() == {"a": 2}
    assert store(tmp_path).get("b") == 0
