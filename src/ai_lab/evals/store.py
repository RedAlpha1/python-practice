"""Small storage helpers every eval shares: content hashes and append-only JSONL files.

Changing what these write would change cache keys and stored results, so they
are kept byte-for-byte equal to the per-eval copies they replaced.
"""

import hashlib
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def sha256_json(payload: Any) -> str:
    """Hash of a JSON payload, stable across key order. default=str only
    touches values JSON can't encode (none of the current payloads)."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_by_key[T](
    path: Path,
    parse: Callable[[dict[str, Any]], T],
    key: Callable[[T], str],
) -> dict[str, T]:
    """key -> parsed line. A line that doesn't parse (a crash mid-write leaves at
    most one half-written last line) is skipped with a warning, not fatal."""
    if not path.exists():
        return {}
    out: dict[str, T] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = parse(json.loads(line))
            out[key(item)] = item
        except (json.JSONDecodeError, KeyError, TypeError):
            logger.warning("skipping %s line %d: not an entry", path, lineno)
    return out


def append_json(path: Path, obj: Any) -> None:
    """One line, written as soon as it exists: a run stopped by a quota keeps
    everything it finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
