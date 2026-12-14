"""Progress events (PRD §4.4 step 1: `stream_mode=["updates","custom"]`).

`emit` writes a custom stream event from inside a node (no-op outside a graph run);
`format_event` turns one streamed chunk into a one-line CLI message, or None to print nothing.
"""

from __future__ import annotations

from typing import Any


def emit(event: str, **data: Any) -> None:
    """Send `{"event": event, **data}` on the custom stream; silently ignored outside a run."""
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
    except Exception:  # noqa: BLE001 - no runnable context (unit tests, direct calls)
        return
    try:
        writer({"event": event, **data})
    except Exception:  # noqa: BLE001 - progress must never break a node
        return


def _len(v: Any) -> int:
    try:
        return len(v)
    except TypeError:
        return 0


def _plan_text(plan: Any) -> str:
    titles = ", ".join(getattr(plan, "title_variants", []) or [])
    where = getattr(plan, "location", None) or "country-wide"
    days = getattr(plan, "date_range", "?")
    return f"{titles} in {where}, last {days} days"


def _update_text(node: str, upd: dict[str, Any]) -> str | None:
    """A message for a finished node, from its state update."""
    if node == "gate_request":
        kind = upd.get("gate_kind")
        if kind in ("greeting", "off_topic"):
            return "Not a hiring request"
        return "Request checked" if kind else None
    if node == "intake":
        role, loc = upd.get("role"), upd.get("location")
        return f"Request read: {role or '?'}" + (f" in {loc}" if loc else "")
    if node == "assess_request":
        status = upd.get("execution_status")
        if status and status != "running":
            return f"Request check: {status}"
        return "Request needs clarification" if upd.get("is_ambiguous") else "Request is clear"
    if node == "clarify":
        return f"Clarification: {upd.get('clarify_action') or 'recorded'}"
    if node in ("plan_search", "broaden_search"):
        plan = upd.get("search_plan")
        if plan is None:
            return None
        prefix = "Search plan" if node == "plan_search" else f"Broadening (level {getattr(plan, 'broaden_level', '?')})"
        return f"{prefix}: {_plan_text(plan)}"
    if node == "review_plan":
        if not upd.get("plan_reviewed"):
            return None
        plan = upd.get("search_plan")
        return f"Search plan edited: {_plan_text(plan)}" if plan is not None else "Search plan approved"
    if node == "tools":
        log = upd.get("fetch_log") or []
        fetched = sum(getattr(r, "fetched_count", 0) for r in log)
        errs = [getattr(r, "error_code", None) for r in log if getattr(r, "error_code", None)]
        return f"Job search: {fetched} postings fetched" + (f" ({', '.join(errs)})" if errs else "")
    if node == "dedupe":
        return (f"Deduplicated: {_len(upd.get('unique_postings'))} unique postings; "
                f"{upd.get('batches_dispatched', 0)} batch(es) to screen")
    if node == "screen_batch":
        return None                      # one line per batch is noise; join_batches reports the total
    if node == "join_batches":
        return f"Screened {upd.get('screened_count', 0)} postings: {upd.get('relevant_count', 0)} relevant"
    if node == "aggregate":
        return f"Analytics computed over {upd.get('postings_analysed', 0)} relevant postings"
    if node == "write_brief":
        return "Brief written" if upd.get("market_brief") is not None else "Brief could not be written"
    if node == "render_export":
        return f"Files written ({upd.get('execution_status', '')})"
    return None


def format_event(chunk: Any) -> str | None:
    """`(mode, data)` from `graph.stream(..., stream_mode=[...])` → a CLI line, or None."""
    if isinstance(chunk, tuple) and len(chunk) == 2 and isinstance(chunk[0], str):
        mode, data = chunk
    else:
        mode, data = "updates", chunk
    if mode == "custom":
        if isinstance(data, dict):
            msg = data.get("message")
            if msg:
                return f"· {msg}"
            ev = data.get("event")
            extra = ", ".join(f"{k}={v}" for k, v in data.items() if k != "event")
            return f"· {ev}" + (f" ({extra})" if extra else "") if ev else None
        return f"· {data}" if data else None
    if mode != "updates" or not isinstance(data, dict):
        return None
    lines: list[str] = []
    for node, upd in data.items():
        if node.startswith("__"):        # __interrupt__ is handled by the CLI
            continue
        text = _update_text(node, upd if isinstance(upd, dict) else {})
        if text:
            lines.append(f"✓ {text}")
    return "\n".join(lines) or None
