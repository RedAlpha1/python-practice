"""Cache for LLM results: in memory always, in a JSONL file when given a path.

Shared by rewrite.py and rerank.py. Library code writes no files on its own
(see llm/usage.py), so the disk part is the caller's choice, per call.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def hash_json(payload: Any) -> str:
    """sha256 of a JSON payload, stable across key order."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class JsonlCache:
    """key -> entry dict. Entries are stored with their "key" field.

    A file is read once per process, on first use; a broken line is skipped.
    Memory keeps at most `max_entries`, oldest dropped first.
    """

    def __init__(self, name: str, max_entries: int = 10_000) -> None:
        self.name = name
        self.max_entries = max_entries
        self._memo: dict[str, dict[str, Any]] = {}
        self._loaded: set[Path] = set()

    def clear(self) -> None:
        """Forget everything in memory: as if the process restarted."""
        self._memo.clear()
        self._loaded.clear()

    def get(self, key: str, path: Path | None = None) -> dict[str, Any] | None:
        if path is not None:
            self._load(path)
        return self._memo.get(key)

    def put(self, key: str, entry: dict[str, Any], path: Path | None = None) -> None:
        entry = {"key": key, **entry}
        self._remember(key, entry)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _remember(self, key: str, entry: dict[str, Any]) -> None:
        self._memo[key] = entry
        while len(self._memo) > self.max_entries:
            del self._memo[next(iter(self._memo))]  # insertion order: oldest first

    def _load(self, path: Path) -> None:
        if path in self._loaded:
            return
        self._loaded.add(path)
        if not path.exists():
            return
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            try:
                entry = json.loads(line)
                self._remember(entry["key"], entry)
            except (json.JSONDecodeError, KeyError, TypeError):
                logger.warning(
                    "skipping %s line %d: not a %s entry", path, lineno, self.name
                )
