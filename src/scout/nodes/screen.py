"""`dispatch_batches`, N8 `screen_batch`, N9 `join_batches` (PRD §4.2, §4.3, §4.1 parallel writes).

`screen_batch` runs in parallel through `Send`, so it writes ONLY reducer fields
(`batch_results`, `screened_ids`, `batch_errors`); an overwrite field would raise InvalidUpdateError.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from scout.config import skill_aliases
from scout.constants import API_CALL_BUDGET, BATCH_SIZE, MAX_BROADEN, PAY_TEXT_MAX_CHARS, SNIPPET_MAX_CHARS
from scout.llm import call_structured
from scout.prompts import load_prompt
from scout.routing import fetch_stop_warning, route_after_fetch
from scout.schemas import (
    BatchError,
    BatchInput,
    BatchLabels,
    Posting,
    PostingForLLM,
    PostingLabel,
    RunIssue,
    salary_signature,
)

_TAG_OPEN = "<posting_data"
_TAG_CLOSE = "</posting_data"


# ---- dispatch ------------------------------------------------------------------------
def todo_ids(unique: dict[str, Posting], screened: dict[str, str]) -> list[str]:
    """Unscreened ids, or ids whose salary signature changed since screening (§4.3, ISS-04)."""
    return sorted(i for i, p in unique.items() if screened.get(i) != salary_signature(p))


def _for_llm(pid: str, p: Posting) -> PostingForLLM:
    pay = p.pay_text or p.salary_snippet
    return PostingForLLM(
        pid=pid, title=p.title, company=p.company, location_display=p.location_display,
        snippet=(p.snippet or "")[:SNIPPET_MAX_CHARS], pay_text=pay[:PAY_TEXT_MAX_CHARS] if pay else None,
        salary_min=p.salary_min, salary_max=p.salary_max, salary_is_predicted=p.salary_is_predicted,
        contract_time=p.contract_time,
    )


def _batches(ids: list[str], unique: dict[str, Posting], state: dict[str, Any], suffix: str) -> list[BatchInput]:
    attempt = int(state.get("search_attempt") or 1)
    out: list[BatchInput] = []
    for n, start in enumerate(range(0, len(ids), BATCH_SIZE), start=1):
        chunk = ids[start:start + BATCH_SIZE]
        id_map = {f"P{k:02d}": sid for k, sid in enumerate(chunk, start=1)}
        out.append(BatchInput(
            batch_id=f"p{attempt}-b{n:02d}{suffix}",
            postings=[_for_llm(pid, unique[sid]) for pid, sid in id_map.items()],
            id_map=id_map,
            role=state.get("role") or "",
            seniority=state.get("seniority"),
            work_mode=state.get("work_mode"),
            salary_sigs={sid: salary_signature(unique[sid]) for sid in chunk},
        ))
    return out


def dispatch_batches(state: dict[str, Any]) -> list[Send] | str:
    """Edge 4: one `Send("screen_batch", BatchInput)` per chunk of BATCH_SIZE; none -> join_batches."""
    unique: dict[str, Posting] = state.get("unique_postings") or {}
    screened: dict[str, str] = state.get("screened_ids") or {}
    todo = todo_ids(unique, screened)
    if not todo:
        return "join_batches"
    new = [i for i in todo if i not in screened]
    again = [i for i in todo if i in screened]
    batches = _batches(new, unique, state, "") + _batches(again, unique, state, "r")
    return [Send("screen_batch", b) for b in batches]


# ---- screen_batch ----------------------------------------------------------------------
def _canonical_skills() -> list[str]:
    try:
        aliases = skill_aliases().get("aliases", {}) or {}
    except Exception:  # noqa: BLE001 - a broken config must not stop screening
        return []
    return sorted(str(k) for k in aliases.keys()) if isinstance(aliases, dict) else []


def system_prompt() -> str:
    skills = _canonical_skills()
    listing = ", ".join(skills) if skills else "(no list configured; use the most common standard name)"
    return load_prompt("screen").replace("{canonical_skills}", listing)


def _safe(text: Any) -> str:
    """Neutralise delimiter tags inside posting text so data can't close its own block (EC-37)."""
    s = "" if text is None else str(text)
    return s.replace(_TAG_CLOSE, "[/posting-data").replace(_TAG_OPEN, "[posting-data")


def _render(p: PostingForLLM) -> str:
    lines = [f"title: {_safe(p.title)}", f"company: {_safe(p.company or 'not given')}",
             f"location: {_safe(p.location_display or 'not given')}"]
    if p.salary_min is not None or p.salary_max is not None:
        lines.append(f"salary_min: {p.salary_min}  salary_max: {p.salary_max}  "
                     f"salary_is_predicted: {str(p.salary_is_predicted).lower()}")
    if p.contract_time:
        lines.append(f"contract_time: {_safe(p.contract_time)}")
    if p.pay_text:
        lines.append(f"pay_text: {_safe(p.pay_text)}")
    lines.append(f"description: {_safe(p.snippet)}")
    body = "\n".join(lines)
    return f'<posting_data id="{p.pid}">\n{body}\n</posting_data>'


def build_messages(batch: BatchInput, postings: list[PostingForLLM]) -> list[Any]:
    pids = ", ".join(p.pid for p in postings)
    header = (f"Requested role: {_safe(batch.role)}\n"
              f"Requested seniority: {batch.seniority or 'any'}\n"
              f"Requested work mode: {batch.work_mode or 'any'}\n\n"
              f"Label each of these {len(postings)} postings, exactly one label per pid: {pids}.\n\n")
    return [SystemMessage(system_prompt()),
            HumanMessage(header + "\n\n".join(_render(p) for p in postings))]


def _label(batch: BatchInput, postings: list[PostingForLLM], models: list[str]) -> dict[str, PostingLabel]:
    """One structured call; returns labels for known pids only (unknown pids dropped, first wins)."""
    res = call_structured(BatchLabels, build_messages(batch, postings), node="screen", role="fast")
    models.append(res.model)
    wanted = {p.pid for p in postings}
    out: dict[str, PostingLabel] = {}
    for lab in res.value.labels:
        if lab.pid in wanted and lab.pid not in out:
            out[lab.pid] = lab
    return out


def screen_batch(batch: BatchInput | dict) -> dict:
    """N8: label one batch; re-run only the missing pids once; failures -> batch_errors (UT-SCR-01…04)."""
    b = batch if isinstance(batch, BatchInput) else BatchInput.model_validate(batch)
    labels: dict[str, PostingLabel] = {}
    reason = ""
    answered = False
    models: list[str] = []
    try:
        labels = _label(b, b.postings, models)
        answered = True
    except Exception as e:  # noqa: BLE001 - StructuredOutputFailed or provider error after the ladder
        reason = f"{type(e).__name__}: {str(e)[:200]}"
    missing = [p for p in b.postings if p.pid not in labels]
    if answered and missing:                       # partial answer (or truncation): retry the gaps once
        try:
            labels.update(_label(b, missing, models))
        except Exception as e:  # noqa: BLE001
            reason = f"{type(e).__name__}: {str(e)[:200]}"
        missing = [p for p in b.postings if p.pid not in labels]

    results = {b.id_map[pid]: lab for pid, lab in labels.items()}
    screened = {sid: b.salary_sigs.get(sid, "") for sid in b.id_map.values()}
    out: dict[str, Any] = {"batch_results": results, "screened_ids": screened}
    if models:
        out["models_used"] = sorted(set(models))   # append reducer: safe under parallel Send writes
    if missing:
        out["batch_errors"] = [BatchError(
            batch_id=b.batch_id, posting_ids=[b.id_map[p.pid] for p in missing],
            reason=reason or f"MISSING_LABELS: {len(missing)} of {len(b.postings)} postings unlabelled")]
    return out


# ---- join_batches -----------------------------------------------------------------------
_CAUSES = {
    "AUTH_FAILED": "The job source rejected the API credentials; check .env",
    "QUOTA_EXHAUSTED": "The job source quota is exhausted; no postings could be fetched",
    "RATE_LIMITED": "The job source rate limit was reached before any postings were fetched",
    "MODEL_DID_NOT_CALL_TOOL": "The AI didn't run the search; no brief produced",
    "LLM_UNAVAILABLE": "AI service unavailable; no brief produced, try again later",
}


def _failure(state: dict[str, Any], unique: dict[str, Posting], screened_count: int) -> RunIssue | None:
    """N9 (a) nothing fetched and no more fetching possible; (b) postings exist but every batch failed."""
    any_ok = any(r.ok for r in state.get("fetch_log") or [])
    fatal = state.get("fatal_fetch_error")
    budget = int(state.get("api_call_budget") or API_CALL_BUDGET)
    spent = int(state.get("api_calls_used") or 0) >= budget
    broadened = int(state.get("broaden_attempts") or 0) >= MAX_BROADEN
    if not any_ok and (fatal or spent or broadened):
        if fatal:
            return RunIssue(code=fatal, message=_CAUSES.get(fatal, f"Fetching failed ({fatal}); no brief produced"))
        why = "within the call budget" if spent else f"after {MAX_BROADEN} broadened searches"
        return RunIssue(code="NO_SUCCESSFUL_FETCH", message=f"No job search call succeeded {why}; no brief produced")
    if unique and screened_count == 0 and state.get("batch_errors"):
        return RunIssue(code="ALL_BATCHES_FAILED",
                        message="Postings were fetched but every screening batch failed; no brief produced")
    return None


def join_batches(state: dict[str, Any]) -> dict:
    """N9: fan-in counts over the current unique postings; failure status; final-pass warning (UT-JOIN-01)."""
    unique: dict[str, Posting] = state.get("unique_postings") or {}
    results: dict[str, PostingLabel] = state.get("batch_results") or {}
    labelled = [results[i] for i in unique if i in results]
    screened_count = len(labelled)
    relevant_count = sum(1 for lab in labelled if lab.relevance == "relevant")
    out: dict[str, Any] = {"screened_count": screened_count, "relevant_count": relevant_count}
    err = _failure(state, unique, screened_count)
    if err is not None:
        out["execution_status"] = "failed"
        out["errors"] = [err]
        return out
    view = {**state, **out}
    if route_after_fetch(view) == "aggregate":
        warn = fetch_stop_warning(view)
        if warn is not None:
            out["warnings"] = [warn]
    return out
