"""Routing functions (PRD §3.2 edge table, §4.3). Pure: they read state and return a node name.

`dispatch_batches` (the fifth) lives in nodes/screen.py because it builds `Send` payloads.
The warning for a final pass that missed the target is built by `fetch_stop_warning`, which
`join_batches` writes (a routing function can't write state).
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph import END

from scout.constants import API_CALL_BUDGET, MAX_BROADEN, MAX_CLARIFY, TARGET_POSTINGS
from scout.schemas import RunIssue

STOP_STATUSES = frozenset({"cancelled", "stopped_not_a_job", "stopped_unsupported_market", "failed"})


def route_after_assess(state: dict[str, Any]) -> str:
    """Edge 1 (MH-04 decision 1): END / clarify / plan_search."""
    if state.get("execution_status") in STOP_STATUSES:
        return END
    if state.get("is_ambiguous") and int(state.get("clarification_attempts") or 0) < MAX_CLARIFY:
        return "clarify"
    return "plan_search"


def route_after_clarify(state: dict[str, Any]) -> str:
    """Edge 2: cancel -> END; answer / skip -> assess_request."""
    if state.get("clarify_action") == "cancel":
        return END
    return "assess_request"


def route_after_fetch_agent(state: dict[str, Any]) -> str:
    """Edge 3: an unanswered AIMessage with tool calls -> tools; otherwise dedupe."""
    if state.get("fatal_fetch_error"):
        return "dedupe"
    msgs = state.get("messages") or []
    last = msgs[-1] if msgs else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "dedupe"


def _can_broaden(state: dict[str, Any]) -> bool:
    budget = int(state.get("api_call_budget") or API_CALL_BUDGET)
    return (int(state.get("broaden_attempts") or 0) < MAX_BROADEN
            and int(state.get("api_calls_used") or 0) < budget
            and not state.get("fatal_fetch_error"))


def route_after_fetch(state: dict[str, Any]) -> str:
    """Edge 5 (MH-04 decision 2, "Enough postings?"): END / aggregate / broaden_search."""
    if state.get("execution_status") == "failed":
        return END
    if int(state.get("relevant_count") or 0) >= TARGET_POSTINGS:
        return "aggregate"
    if _can_broaden(state):
        return "broaden_search"
    return "aggregate"


def route_after_review(state: dict[str, Any]) -> str:
    """After review_plan: cancelled -> END; approved / edited / not asked -> fetch_agent."""
    if state.get("execution_status") in STOP_STATUSES:
        return END
    return "fetch_agent"


def route_after_broaden(state: dict[str, Any]) -> str:
    """After broaden_search: cancelled -> END; user kept the area -> aggregate; else fetch again."""
    if state.get("execution_status") in STOP_STATUSES:
        return END
    if state.get("widen_declined"):
        return "aggregate"
    return "fetch_agent"


def fetch_stop_warning(state: dict[str, Any]) -> RunIssue | None:
    """The warning for a run that goes to `aggregate` below target (§4.3, EC-02, EC-13)."""
    if state.get("execution_status") == "failed":
        return None
    n = int(state.get("relevant_count") or 0)
    if n >= TARGET_POSTINGS or _can_broaden(state):
        return None
    fatal = state.get("fatal_fetch_error")
    attempts = int(state.get("broaden_attempts") or 0)
    if fatal:
        return RunIssue(code="FETCH_STOPPED",
                        message=f"Fetching stopped early ({fatal}); analysed the {n} relevant postings found")
    if attempts >= MAX_BROADEN:
        return RunIssue(code="THIN_DATA_RETRIES_EXHAUSTED",
                        message=f"Target {TARGET_POSTINGS} not reached after {attempts} broadened searches; "
                                f"{n} relevant postings analysed")
    return RunIssue(code="FETCH_STOPPED",
                    message=f"Call budget used before the target {TARGET_POSTINGS} was reached; "
                            f"{n} relevant postings analysed")


def route_after_gate(state: dict[str, Any]) -> str:
    """After gate_request: greeting / off-topic (stopped_not_a_job) -> END; anything else -> intake."""
    if state.get("gate_kind") in ("greeting", "off_topic") and state.get("execution_status") in STOP_STATUSES:
        return END
    return "intake"
