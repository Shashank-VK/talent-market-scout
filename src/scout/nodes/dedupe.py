"""N7 `dedupe` (PRD §4.2, §4.6A): rebuild `unique_postings` from all `raw_postings` every time (B8)."""

from __future__ import annotations

import math
from typing import Any

from scout.constants import BATCH_SIZE
from scout.schemas import Posting


def _dedupe(raw: list[Posting]) -> Any:
    """Lazy import: analysis/dedupe.py is owned by another build agent."""
    from scout.analysis.dedupe import dedupe

    return dedupe(raw)


def dedupe_node(state: dict[str, Any]) -> dict:
    """N7: funnel counters + the number of batches `dispatch_batches` will send."""
    from scout.nodes.screen import todo_ids

    raw = list(state.get("raw_postings") or [])
    res = _dedupe(raw)
    unique: dict[str, Posting] = dict(res.unique)
    todo = todo_ids(unique, state.get("screened_ids") or {})
    new = [i for i in todo if i not in (state.get("screened_ids") or {})]
    rescreen = len(todo) - len(new)
    batches = math.ceil(len(new) / BATCH_SIZE) + math.ceil(rescreen / BATCH_SIZE)
    return {
        "unique_postings": unique,
        "retrieved_postings": len(raw),
        "duplicates_removed": int(getattr(res, "duplicates_removed", 0)),
        "missing_id_removed": int(getattr(res, "missing_id_removed", 0)),
        "multi_location_merged": int(getattr(res, "multi_location_merged", 0)),
        "batches_dispatched": batches,
    }
