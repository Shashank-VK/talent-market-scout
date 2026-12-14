"""N5 `fetch_agent` and N6 `tools` (PRD §3.4, §4.2, §4.5).

Real, model-driven tool calling: the model chooses each `search_jobs` call; Python only checks the
caps before calling the model, writes the per-pass plan message, and reads fatal error codes.
Messages are append-only (reasoning blocks must stay byte-identical).
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.prebuilt import ToolNode

from scout.constants import API_CALL_BUDGET, CALLS_PER_PASS, FETCH_TURNS_PER_PASS
from scout.llm import get_llm, log_model_failure, model_name, parallel_flag_supported
from scout.prompts import load_prompt
from scout.schemas import RunIssue, SearchPlan
from scout.tools.sources import FATAL_ERRORS

MODEL_DID_NOT_CALL_TOOL = "MODEL_DID_NOT_CALL_TOOL"
LLM_UNAVAILABLE = "LLM_UNAVAILABLE"

FATAL_MESSAGES: dict[str, str] = {
    "AUTH_FAILED": "The job source rejected the API credentials; check .env",
    "QUOTA_EXHAUSTED": "The job source quota is exhausted; try again later",
    "RATE_LIMITED": "The job source rate limit was reached; fetching stopped",
    MODEL_DID_NOT_CALL_TOOL: "The AI didn't run the search",
    LLM_UNAVAILABLE: "AI service unavailable; try again later",
}

REMINDER = ("You did not call the search_jobs tool. Call search_jobs now with variant 1 of the plan, "
            "page 1, using the plan's country, location and window. Do not answer in text.")


def _tools() -> list[Any]:
    """Lazy import: `search_jobs` is owned by tools/search.py (parallel build)."""
    from scout.tools.search import search_jobs

    return [search_jobs]


def make_tool_node() -> ToolNode:
    """N6: the standard ToolNode; argument errors become error ToolMessages (§3.4 step 3)."""
    return ToolNode(_tools(), handle_tool_errors=True)


# ---- helpers -------------------------------------------------------------------------
def calls_this_pass(state: dict[str, Any]) -> int:
    """Counted `fetch_log` records for the current pass (B6: derived, never stored)."""
    attempt = int(state.get("search_attempt") or 1)
    return sum(1 for r in state.get("fetch_log") or [] if r.counted and r.pass_no == attempt)


def caps_reached(state: dict[str, Any]) -> bool:
    """§4.2 N5 cap check: run budget, calls per pass, model turns per pass."""
    budget = int(state.get("api_call_budget") or API_CALL_BUDGET)
    return (int(state.get("api_calls_used") or 0) >= budget
            or calls_this_pass(state) >= CALLS_PER_PASS
            or int(state.get("fetch_turns_this_pass") or 0) >= FETCH_TURNS_PER_PASS)


def _error_codes(content: Any) -> list[str]:
    if isinstance(content, list):
        content = "".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    raw = list(data.get("errors") or [])
    if data.get("error_code"):
        raw.append(data["error_code"])
    return [str(e).split(":")[0].strip() for e in raw]


def fatal_from_messages(messages: list[BaseMessage]) -> str | None:
    """First fatal code in the ToolMessages written since the last AIMessage."""
    tail: list[ToolMessage] = []
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            break
        if isinstance(m, ToolMessage):
            tail.append(m)
    for m in reversed(tail):
        for code in _error_codes(m.content):
            if code in FATAL_ERRORS:
                return code
    return None


def _pass_message(state: dict[str, Any], plan: SearchPlan) -> HumanMessage:
    budget = int(state.get("api_call_budget") or API_CALL_BUDGET)
    remaining = max(0, budget - int(state.get("api_calls_used") or 0))
    this_pass = max(0, min(CALLS_PER_PASS - calls_this_pass(state), remaining))
    attempt = int(state.get("search_attempt") or 1)
    plan_json = plan.model_dump(mode="json", exclude={"alternate_titles"})
    head = (f"Broadened plan, level {plan.broaden_level} (search pass {attempt})."
            if attempt > 1 else "Search plan (search pass 1).")
    where = plan.location if plan.location else "omit `where` (country-wide)"
    return HumanMessage(
        f"{head}\n"
        f"Plan: {json.dumps(plan_json)}\n"
        f"Calls remaining: {remaining} for the run, {this_pass} this pass.\n"
        f"Rules:\n"
        f"- At most {CALLS_PER_PASS} search_jobs calls this pass, one call per turn.\n"
        f"- Use country=\"{plan.country}\", where: {where}, max_days_old={plan.date_range}, "
        f"title_only={str(plan.title_only).lower()}.\n"
        + (f"- Start with variant 1 (\"{plan.title_variants[0]}\") page 1.\n" if attempt == 1 else
           "- Start with the title variants and area you have NOT searched yet; an earlier query sent again "
           "returns DUPLICATE_QUERY and wastes a turn.\n") +
        f"- Ask for page 2 only if the last result said has_more_pages and unique_total_so_far is below "
        f"about {int(plan.target_postings * 1.5)}; otherwise move to the next variant.\n"
        f"- Never repeat a call you already made. Stop (reply without a tool call) when "
        f"calls_remaining_this_pass is 0 or you have enough postings."
    )


def _bind(fallback: bool) -> tuple[Any, str]:
    base = get_llm("reasoning", "fetch", fallback=fallback)
    kw = {"parallel_tool_calls": False} if parallel_flag_supported("reasoning") else {}
    return base.bind_tools(_tools(), **kw), model_name(base)


def _has_tool_call(msg: Any) -> bool:
    return isinstance(msg, AIMessage) and bool(msg.tool_calls)


# ---- N5 ---------------------------------------------------------------------------------
def fetch_agent(state: dict[str, Any]) -> dict:
    """N5: cap check -> pass message (once per pass) -> one model turn (+ reminder/fallback ladder)."""
    if state.get("fatal_fetch_error"):
        return {}
    history: list[BaseMessage] = list(state.get("messages") or [])
    fatal = fatal_from_messages(history)
    if fatal:
        return {"fatal_fetch_error": fatal,
                "warnings": [RunIssue(code=fatal, message=FATAL_MESSAGES.get(fatal, fatal))]}
    if caps_reached(state):
        return {}

    plan: SearchPlan | None = state.get("search_plan")
    attempt = int(state.get("search_attempt") or 1)
    turns = int(state.get("fetch_turns_this_pass") or 0)
    new: list[BaseMessage] = []
    out: dict[str, Any] = {}

    if plan is not None and state.get("pass_message_written") != attempt:
        if not any(isinstance(m, SystemMessage) for m in history):
            new.append(SystemMessage(load_prompt("fetch_agent")))
        new.append(_pass_message(state, plan))
        out["pass_message_written"] = attempt

    first_turn = turns == 0
    models: list[str] = []
    known = set(state.get("models_used") or [])

    def call(fallback: bool) -> AIMessage | None:
        nonlocal turns
        try:
            llm, name = _bind(fallback)
        except Exception as e:  # noqa: BLE001 - no key / provider unavailable
            log_model_failure("fetch_agent", f"{type(e).__name__}: {str(e)[:300]}")
            return None
        if name not in known and name not in models:
            models.append(name)
        turns += 1
        try:
            msg = llm.invoke(history + new)
        except Exception as e:  # noqa: BLE001 - provider error after the SDK retries
            log_model_failure("fetch_agent", f"{name}: {type(e).__name__}: {str(e)[:300]}")
            return None
        return msg if isinstance(msg, AIMessage) else AIMessage(content=str(getattr(msg, "content", msg)))

    msg = call(False)
    if msg is None:                                   # primary errored -> fallback
        msg = call(True)
        if msg is None:
            out["fatal_fetch_error"] = LLM_UNAVAILABLE
            out["warnings"] = [RunIssue(code=LLM_UNAVAILABLE, message=FATAL_MESSAGES[LLM_UNAVAILABLE])]
    if msg is not None:
        new.append(msg)
        if first_turn and not _has_tool_call(msg):
            new.append(HumanMessage(REMINDER))
            retry = call(False)
            if retry is not None:
                new.append(retry)
            if retry is None or not _has_tool_call(retry):
                fb = call(True)
                if fb is not None:
                    new.append(fb)
                if fb is None or not _has_tool_call(fb):
                    out["fatal_fetch_error"] = MODEL_DID_NOT_CALL_TOOL
                    out["warnings"] = [RunIssue(code=MODEL_DID_NOT_CALL_TOOL,
                                                message=FATAL_MESSAGES[MODEL_DID_NOT_CALL_TOOL])]

    out["fetch_turns_this_pass"] = turns
    if new:
        out["messages"] = new
    if models:
        out["models_used"] = models
    return out
