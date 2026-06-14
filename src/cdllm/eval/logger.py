"""Append-only JSONL experiment logger.

Mirrors ``clauseguard-llm-graphtm/src/clauseguard/eval/logger.py``. Every row
carries a ``_kind`` discriminator so a single log file can be subset by row
type (run metadata vs per-decision records) after the run.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _default(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


class ExperimentLogger:
    """Write one JSON object per line to ``path`` in append mode."""

    def __init__(self, path: str | Path, run_meta: dict | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if run_meta is not None:
            self.log({"_kind": "run_meta", **run_meta})

    def log(self, record: Any) -> None:
        """Append a single record, normalising dataclasses and scalars to dicts."""
        if dataclasses.is_dataclass(record) and not isinstance(record, type):
            record = dataclasses.asdict(record)
        elif not isinstance(record, dict):
            record = {"value": record}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=_default))
            f.write("\n")

    def log_decision(
        self,
        *,
        item_id: str,
        true_label: int,
        pred_label: int,
        route: str,
        margin: float,
        abstained: bool,
        class_scores: list[int] | None = None,
        firing_clause_ids: list[int] | None = None,
        receipt_path: str | None = None,
        extra: dict | None = None,
    ) -> None:
        """Log one clause-driven control decision with a fixed schema."""
        rec: dict[str, Any] = {
            "_kind": "decision",
            "item_id": item_id,
            "true_label": int(true_label),
            "pred_label": int(pred_label),
            "route": route,
            "margin": float(margin),
            "abstained": bool(abstained),
            "class_scores": class_scores,
            "firing_clause_ids": firing_clause_ids or [],
            "receipt_path": receipt_path,
        }
        if extra:
            rec.update(extra)
        self.log(rec)
