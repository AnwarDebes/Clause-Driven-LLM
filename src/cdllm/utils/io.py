"""Deterministic serialisation, hashing, and JSONL helpers.

This module is the single source of determinism for the whole package. Every
audit hash and every HMAC signature in :mod:`cdllm.verify` runs over the
canonical JSON produced here, so that two structurally identical objects hash
identically regardless of key order or whitespace.

Mirrors ``clauseguard-llm-graphtm/src/clauseguard/utils/io.py`` so that audit
artefacts produced by the two systems use byte-compatible canonicalisation. A
Clause-Driven-LLM routing receipt and a ClauseGuard verification receipt can
therefore be hashed and compared with the same machinery.

Canonical form
--------------
``canonical_json`` emits ``sort_keys=True`` with the compact ``(",", ":")``
separators and a stable ``default`` for the handful of non-JSON types we hash
(dataclasses, sets, bytes, numpy arrays). Nothing else is allowed into a hash.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator


def _default(obj: Any) -> Any:
    """JSON ``default`` for the non-native types we need to hash or log.

    The case order is load bearing: dataclasses first, then set-likes (sorted
    so membership hashes order-independently), then bytes, then anything that
    exposes ``.tolist()`` (numpy arrays and scalars). Everything else raises so
    a silent, non-deterministic ``repr`` never sneaks into a hash.
    """
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, bytes):
        return obj.hex()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def canonical_json(obj: Any) -> str:
    """Canonical JSON string: sorted keys, no whitespace, stable defaults."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def sha256_of(obj: Any) -> str:
    """SHA-256 hex digest of ``obj``.

    A ``str`` is hashed verbatim (it is already a canonical surface form); any
    other object is canonicalised through :func:`canonical_json` first.
    """
    payload = obj if isinstance(obj, str) else canonical_json(obj)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_jsonl(path: str | Path, rows: Iterable[Any], *, gzip_output: bool = False) -> None:
    """Write ``rows`` as one JSON object per line.

    Transparent gzip is used when ``gzip_output`` is set or ``path`` ends with
    ``.gz``. Parent directories are created on demand.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    use_gzip = gzip_output or p.suffix == ".gz"
    opener = gzip.open if use_gzip else open
    with opener(p, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=_default))
            f.write("\n")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield one parsed object per non-blank line, gzip-aware."""
    p = Path(path)
    use_gzip = p.suffix == ".gz"
    opener = gzip.open if use_gzip else open
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def save_json(path: str | Path, obj: Any, *, indent: int = 2) -> None:
    """Pretty-print ``obj`` to ``path`` (human readable, not for hashing)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, default=_default, sort_keys=True)
        f.write("\n")


def load_json(path: str | Path) -> Any:
    """Load a JSON document from ``path``."""
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def cache_path(*parts: str, base: str | None = None) -> Path:
    """Resolve a cache file path under the project cache directory.

    The base directory is ``CDLLM_CACHE_DIR`` if set, else ``~/.cache/cdllm``.
    Parent directories are created on demand.
    """
    root = Path(base or os.environ.get("CDLLM_CACHE_DIR", "~/.cache/cdllm")).expanduser()
    p = root.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
