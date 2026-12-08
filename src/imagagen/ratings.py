"""Checkpoint ratings: user/checkpoint-ratings.json, model id -> 0..3.

0 (unrated) is not stored: setting a rating of 0 removes the entry, so the
file only lists checkpoints the user actually rated.

Keyed by the model id (the path under ``models/<family>/``, see
:func:`imagagen.models`), NOT by the model configuration: every configuration
of one checkpoint (file configurations and the in-memory default entry)
reports the same stars, and the rating survives renaming or deleting a
configuration. It is written by ``POST /api/model-configs`` (the model
configuration dialog), which stores it alongside the config save - so rating
an unconfigured checkpoint materializes its default entry into a file
configuration, exactly like every other edit in that dialog does.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

MAX_RATING = 3


class CheckpointRatings:
    """Loads/saves user/checkpoint-ratings.json. Thread-safe (saves are rare)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()

    def _load(self) -> dict[str, int]:
        try:
            data = json.loads(self.path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        # a hand-edited file may carry junk (or a stale 0): only keep the
        # ratings that are actually meaningful
        return {k: v for k, v in data.items()
                if isinstance(v, int) and 0 < v <= MAX_RATING}

    def all(self) -> dict[str, int]:
        """Every stored rating (checkpoints without an entry are unrated)."""
        with self._lock:
            return self._load()

    def get(self, model_id: str) -> int:
        return self._load().get(model_id, 0)

    def set(self, model_id: str, rating: int) -> None:
        """Store the rating; 0 (unrated) removes the entry."""
        with self._lock:
            data = self._load()
            if rating:
                data[model_id] = rating
            else:
                data.pop(model_id, None)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                           "utf-8")
            tmp.replace(self.path)
