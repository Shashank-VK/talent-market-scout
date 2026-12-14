"""The `search_jobs` LangChain tool (PRD §3.4, §4.5).

The model proposes arguments; every check runs here before any HTTP: title, country lock, window,
pagination guard, duplicate query, budget gate (run / pass / turn caps + the A-30 index backstop).
The tool returns a `Command`: postings go to `raw_postings`, the model sees only a compact JSON
ToolMessage (counts, never titles or snippets).
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import BaseModel, Field

from scout.constants import (
    ALLOWED_WINDOWS,
    API_CALL_BUDGET,
    CALLS_PER_PASS,
    FETCH_TURNS_PER_PASS,
    MAX_PAGE,
    TOOL_MESSAGE_MAX_CHARS,
    CountryCode,
)
from scout.schemas import FetchRecord, Posting, TotalObs
from scout.tools.http import query_key
from scout.tools.sources import SourceQuery, SourceResult, get_job_source

TITLE_MIN, TITLE_MAX = 2, 60
_URL = re.compile(r"(?:https?://|www\.)|\b[\w-]+\.(?:com|net|org|io|in|co|uk)\b", re.I)
_CTRL = re.compile(r"[\x00-\x1f\x7f]")


class SearchJobsArgs(BaseModel):
    """Model-visible arguments of `search_jobs` (§4.5 tool interface contract)."""

    title: str = Field(description="One job-title variant from the plan, e.g. 'Data Analyst'.")
    country: CountryCode = Field(description="Two-letter country code from the plan.")
    where: str | None = Field(None, max_length=80,
                              description="Location text, e.g. 'Bangalore'; omit for country-wide.")
    page: int = Field(1, ge=1, le=MAX_PAGE, description="Result page, 1 first.")
    max_days_old: int = Field(60, description="Posting age window in days: 30, 60 or 90.")
    title_only: bool = Field(True, description="Match the title only (narrower, more precise).")
    tool_call_id: Annotated[str, InjectedToolCallId]
    state: Annotated[dict, InjectedState]


# ---- small state helpers ---------------------------------------------------------
def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _records(state: dict) -> list[FetchRecord]:
    return [r if isinstance(r, FetchRecord) else FetchRecord.model_validate(r)
            for r in state.get("fetch_log") or []]


def _seen_ids(state: dict) -> set[str]:
    return {_get(p, "id") for p in state.get("raw_postings") or [] if _get(p, "id")}


def _call_index(state: dict, tool_call_id: str) -> int:
    """A-30 backstop: position of this call among the last AIMessage's tool calls (0 if unknown)."""
    for msg in reversed(state.get("messages") or []):
        if isinstance(msg, AIMessage):
            for i, tc in enumerate(msg.tool_calls or []):
                if tc.get("id") == tool_call_id:
                    return i
            return 0
    return 0


def _check_title(title: str, plan: Any) -> tuple[str | None, list[str]]:
    t = title.strip()
    if not TITLE_MIN <= len(t) <= TITLE_MAX or _CTRL.search(title) or _URL.search(t):
        return "INVALID_TITLE", []
    variants = [v.strip().lower() for v in _get(plan, "title_variants", None) or []]
    return None, (["TITLE_NOT_IN_PLAN"] if variants and t.lower() not in variants else [])


def _request_key(country: str, title: str, where: str | None, page: int, max_days_old: int,
                 title_only: bool) -> str:
    """The request the active source would actually send; two calls with the same key return the same data."""
    src = get_job_source()
    fn = getattr(src, "request_key", None)
    if callable(fn):
        return fn(SourceQuery(title=title, country=country, where=where, page=page,
                              max_days_old=max_days_old, title_only=title_only))
    return query_key(country, title, where, page, max_days_old, title_only)


def _gate(state: dict, records: list[FetchRecord], args: dict, key: str, idx: int) -> str | None:
    """Return a refusal code, or None when the call may run (§4.5 order)."""
    if args["country"] != state.get("country"):
        return "COUNTRY_MISMATCH"
    plan = state.get("search_plan")
    date_range = _get(plan, "date_range", max(ALLOWED_WINDOWS))
    if args["max_days_old"] not in ALLOWED_WINDOWS or args["max_days_old"] > date_range:
        return "WINDOW_TOO_WIDE"
    if args["page"] > 1:
        prev = query_key(args["country"], args["title"], args["where"], args["page"] - 1,
                         args["max_days_old"], args["title_only"])
        prev_req = _request_key(args["country"], args["title"], args["where"], args["page"] - 1,
                                args["max_days_old"], args["title_only"])
        if not any(r.ok and r.has_more_pages and (r.query_key == prev or _request_key(
                r.country, r.title, r.where, r.page, r.max_days_old, r.title_only) == prev_req)
                for r in records):
            return "NO_MORE_PAGES"
    if any(r.query_key == key and r.counted and r.ok for r in records):
        return "DUPLICATE_QUERY"
    rkey = _request_key(args["country"], args["title"], args["where"], args["page"],
                        args["max_days_old"], args["title_only"])
    if any(r.counted and r.ok and _request_key(r.country, r.title, r.where, r.page, r.max_days_old,
                                                r.title_only) == rkey for r in records):
        return "DUPLICATE_QUERY"   # same request at the source (live run: JSearch maps 60 and 90 days alike)
    used = int(state.get("api_calls_used") or 0) + idx
    if used >= int(state.get("api_call_budget") or API_CALL_BUDGET):
        return "BUDGET_EXHAUSTED"
    attempt = int(state.get("search_attempt") or 1)
    if sum(1 for r in records if r.counted and r.pass_no == attempt) + idx >= CALLS_PER_PASS:
        return "PASS_LIMIT"
    if int(state.get("fetch_turns_this_pass") or 0) > FETCH_TURNS_PER_PASS:
        return "TURN_CAP"
    return None


def _remaining(state: dict, records: list[FetchRecord], extra: int) -> tuple[int, int]:
    attempt = int(state.get("search_attempt") or 1)
    budget = int(state.get("api_call_budget") or API_CALL_BUDGET)
    used = int(state.get("api_calls_used") or 0) + extra
    this_pass = sum(1 for r in records if r.counted and r.pass_no == attempt) + extra
    return max(0, budget - used), max(0, CALLS_PER_PASS - this_pass)


def compact_message(payload: dict[str, Any]) -> str:
    """Compact JSON for the model; asserted <= TOOL_MESSAGE_MAX_CHARS (§3.4)."""
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    while len(text) > TOOL_MESSAGE_MAX_CHARS and payload["warnings"]:
        payload["warnings"] = payload["warnings"][:-1]
        text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    assert len(text) <= TOOL_MESSAGE_MAX_CHARS, "compact ToolMessage over the cap"
    return text


def _payload(args: dict, *, fetched: int = 0, new: int = 0, unique: int = 0, total: int | None = None,
             more: bool = False, remaining: tuple[int, int] = (0, 0), cached: bool = False,
             warnings: list[str] | None = None, errors: list[str] | None = None) -> dict[str, Any]:
    return {
        "query_used": {k: args[k] for k in ("title", "country", "where", "page", "max_days_old",
                                            "title_only")},
        "fetched_count": fetched, "new_ids_in_call": new, "unique_total_so_far": unique,
        "source_total_count": total, "has_more_pages": more,
        "calls_remaining": remaining[0], "calls_remaining_this_pass": remaining[1],
        "cached": cached, "warnings": list(warnings or []), "errors": list(errors or []),
    }


def _record(state: dict, args: dict, key: str, **kw: Any) -> FetchRecord:
    return FetchRecord(**{"pass": int(state.get("search_attempt") or 1)}, query_key=key,
                       title=args["title"], country=args["country"], where=args["where"],
                       page=args["page"], max_days_old=args["max_days_old"],
                       title_only=args["title_only"], **kw)


def _refuse(state: dict, records: list[FetchRecord], args: dict, key: str, code: str,
            warnings: list[str], tool_call_id: str) -> Command:
    """Answer a refused call: error ToolMessage + uncounted FetchRecord, no HTTP, no budget."""
    earlier = next((r for r in records if r.query_key == key and r.counted and r.ok), None)
    extra = {}
    if code == "DUPLICATE_QUERY" and earlier is not None:
        extra = {"fetched": earlier.fetched_count, "more": earlier.has_more_pages}
    content = compact_message(_payload(args, unique=len(_seen_ids(state)),
                                       remaining=_remaining(state, records, 0),
                                       warnings=warnings, errors=[code], **extra))
    rec = _record(state, args, key, counted=False, ok=False, error_code=code, warnings=warnings)
    return Command(update={
        "fetch_log": [rec],
        "messages": [ToolMessage(content=content, tool_call_id=tool_call_id, name="search_jobs",
                                 status="error")],
    })


def _execute(state: dict, records: list[FetchRecord], args: dict, key: str, warnings: list[str],
             tool_call_id: str) -> Command:
    """Run one counted call through the active `JobSource` and build the state update."""
    attempt = int(state.get("search_attempt") or 1)
    res: SourceResult = get_job_source().search(
        SourceQuery(title=args["title"].strip(), country=args["country"], where=args["where"],
                    page=args["page"], max_days_old=args["max_days_old"],
                    title_only=args["title_only"]), pass_no=attempt)
    postings: list[Posting] = list(res.postings) if res.ok else []
    seen = _seen_ids(state)
    call_ids = {p.id for p in postings}
    new_ids = len(call_ids - seen)
    all_warnings = warnings + list(res.warnings)
    errors = [res.error_code] if res.error_code else []
    content = compact_message(_payload(
        args, fetched=len(postings), new=new_ids, unique=len(seen | call_ids), total=res.total,
        more=res.has_more_pages if res.ok else False, remaining=_remaining(state, records, 1),
        cached=res.cached, warnings=all_warnings, errors=errors))
    rec = _record(state, args, key, counted=True, ok=res.ok, cached=res.cached,
                  fetched_count=len(postings), new_ids=new_ids,
                  has_more_pages=res.has_more_pages if res.ok else False,
                  http_attempts=res.http_attempts, error_code=res.error_code, warnings=all_warnings)
    update: dict[str, Any] = {
        "raw_postings": postings,
        "fetch_log": [rec],
        "api_calls_used": 1,
        "market_totals": [TotalObs(query_key=key, count=res.total, pass_no=attempt,
                                   title=args["title"], where=args["where"],
                                   max_days_old=args["max_days_old"])] if res.ok else [],
        "messages": [ToolMessage(content=content, tool_call_id=tool_call_id, name="search_jobs",
                                 status="success" if res.ok else "error")],
    }
    return Command(update=update)


@tool("search_jobs", args_schema=SearchJobsArgs)
def search_jobs(title: str, country: str, where: str | None = None, page: int = 1,
                max_days_old: int = 60, title_only: bool = True, *,
                tool_call_id: Annotated[str, InjectedToolCallId],
                state: Annotated[dict, InjectedState]) -> Command:
    """Search for real job postings. Use one title variant per call, and the country code from the plan. Page 1 first; ask for page 2 only if the previous result said `has_more_pages` and you still need postings. Each call costs one unit of a limited budget, shown as `calls_remaining` and `calls_remaining_this_pass`; stop when either is 0. Returns counts only; the postings are stored for analysis, and you will not see them."""  # noqa: E501
    args = {"title": title, "country": country, "where": where, "page": page,
            "max_days_old": max_days_old, "title_only": title_only}
    records = _records(state)
    key = query_key(country, title, where, page, max_days_old, title_only)
    code, warnings = _check_title(title, state.get("search_plan"))
    if code is None:
        code = _gate(state, records, args, key, _call_index(state, tool_call_id))
    if code is not None:
        return _refuse(state, records, args, key, code, warnings, tool_call_id)
    return _execute(state, records, args, key, warnings, tool_call_id)
