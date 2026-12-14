"""N4 `plan_search` and N10 `broaden_search` (PRD §4.2, §3.3 Scenario C).

The LLM drafts title variants only; Python owns every number in the plan (ISS-01).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from scout.constants import (
    BROADEN_WINDOW_DAYS,
    COUNTRY_NAMES,
    FIRST_PASS_WINDOW_DAYS,
    MAX_BROADEN,
    MAX_TITLE_VARIANTS,
    TARGET_POSTINGS,
)
from scout.llm import StructuredOutputFailed, call_structured
from scout.prompts import load_prompt
from scout.schemas import (
    ClarificationInterrupt,
    ClarificationResume,
    ClarifyingQuestion,
    PlanDraft,
    QAPair,
    RequestEcho,
    RunIssue,
    SearchPlan,
)

MAX_TITLE_CHARS = 60
MAX_ALTERNATES = 4
LEVEL1_EXTRA_VARIANTS = 2
DEFAULT_COUNTRY = "us"

_SENIORITY_WORDS = re.compile(
    r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|head|chief|intern|internship|trainee|"
    r"graduate|entry[- ]level|mid[- ]level|mid|associate|i{1,3}|iv)\b",
    re.I,
)
# Deterministic synonyms for level-1 broadening when the planner gave no alternates.
_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("developer", "engineer"),
    ("engineer", "developer"),
    ("programmer", "developer"),
    ("analyst", "specialist"),
    ("manager", "lead"),
    ("designer", "specialist"),
)


# ---- helpers -------------------------------------------------------------------
def _clean_title(t: str) -> str:
    t = re.sub(r"\s+", " ", str(t or "")).strip()
    return t[:MAX_TITLE_CHARS].strip()


def _unique(titles: list[str], limit: int, exclude: list[str] | None = None) -> list[str]:
    seen = {x.casefold() for x in (exclude or [])}
    out: list[str] = []
    for raw in titles:
        t = _clean_title(raw)
        if len(t) < 2 or t.casefold() in seen:
            continue
        seen.add(t.casefold())
        out.append(t)
        if len(out) >= limit:
            break
    return out


def _country(state: dict[str, Any]) -> tuple[str, list[RunIssue]]:
    c = state.get("country")
    if c:
        return c, []
    return DEFAULT_COUNTRY, [RunIssue(code="COUNTRY_DEFAULTED",
                                      message=f"No country resolved; searched {COUNTRY_NAMES[DEFAULT_COUNTRY]}")]


def build_plan(role: str, draft: PlanDraft | None, location: str | None, country: str) -> SearchPlan:
    """Python side of N4: clamp variants (1-4, unique, <= 60 chars, role first); constants for the rest."""
    role_t = _clean_title(role) or "Unknown role"
    variants = _unique([role_t] + list(draft.title_variants if draft else []), MAX_TITLE_VARIANTS)
    alternates = _unique(list(draft.alternate_titles if draft else []), MAX_ALTERNATES, exclude=variants)
    return SearchPlan(
        title_variants=variants,
        location=location or None,
        date_range=FIRST_PASS_WINDOW_DAYS,
        target_postings=TARGET_POSTINGS,
        country=country,
        title_only=True,
        broaden_level=0,
        alternate_titles=alternates,
    )


# ---- N4 --------------------------------------------------------------------------
def plan_search(state: dict[str, Any]) -> dict:
    """N4: LLM `PlanDraft` -> Python-built `SearchPlan`; deterministic fallback on failure (UT-PLAN-01…03)."""
    role = state.get("role") or ""
    location = state.get("location")
    country, warnings = _country(state)
    request = {
        "role": role, "location": location, "country": country,
        "country_name": COUNTRY_NAMES.get(country, country),
        "seniority": state.get("seniority"), "work_mode": state.get("work_mode"),
    }
    messages = [SystemMessage(load_prompt("plan")),
                HumanMessage("Draft the title variants for this request:\n" + json.dumps(request))]
    out: dict[str, Any] = {}
    draft: PlanDraft | None = None
    try:
        res = call_structured(PlanDraft, messages, node="plan")
        draft = res.value
        out["models_used"] = [res.model]
    except (StructuredOutputFailed, Exception) as e:  # noqa: BLE001 - any LLM failure -> fallback plan
        warnings.append(RunIssue(code="PLAN_FALLBACK",
                                 message=f"Search plan built without the LLM ({type(e).__name__})"))
    plan = build_plan(role, draft, location, country)
    out.update({
        "search_plan": plan,
        "search_plans_used": [plan],
        "search_attempt": 1,
        "broaden_attempts": 0,
        "fetch_turns_this_pass": 0,
    })
    if warnings:
        out["warnings"] = warnings
    return out


# ---- N10 -------------------------------------------------------------------------
def _deterministic_variants(role: str, existing: list[str]) -> list[str]:
    """Drop seniority words, then swap in common synonyms (level-1 fallback)."""
    base = re.sub(r"\s+", " ", _SENIORITY_WORDS.sub(" ", role)).strip(" -,/")
    cands: list[str] = []
    if base and base.casefold() != role.casefold():
        cands.append(base)
    src = base or role
    for a, b in _SYNONYMS:
        if re.search(rf"\b{a}\b", src, re.I):
            cands.append(re.sub(rf"\b{a}\b", lambda m, b=b: b.title() if m.group(0)[0].isupper() else b,
                                src, count=1, flags=re.I))
            break
    return _unique(cands, LEVEL1_EXTRA_VARIANTS, exclude=existing)


def _region_from_relevant(state: dict[str, Any]) -> str | None:
    """Most common region element (location_area[1]) among relevant postings; ties -> alphabetical."""
    unique = state.get("unique_postings") or {}
    counts: Counter[str] = Counter()
    for pid, label in (state.get("batch_results") or {}).items():
        p = unique.get(pid)
        if p is None or getattr(label, "relevance", None) != "relevant":
            continue
        area = list(p.location_area or [])
        if len(area) >= 2 and str(area[1]).strip():
            counts[str(area[1]).strip()] += 1
    if not counts:
        return None
    top = max(counts.values())
    return sorted(r for r, c in counts.items() if c == top)[0]


def _is_region_level(loc: str, state: dict[str, Any]) -> bool:
    """True when the searched location already names a region (or the country)."""
    key = loc.casefold().strip()
    country = state.get("country") or ""
    names = {country.casefold(), COUNTRY_NAMES.get(country, "").casefold()}
    if key in names:
        return True
    pr = (state.get("parent_region") or "").casefold().strip()
    if pr and key == pr:
        return True
    for p in (state.get("unique_postings") or {}).values():
        area = list(p.location_area or [])
        if len(area) >= 2 and str(area[1]).casefold().strip() == key and \
                (len(area) < 3 or str(area[2]).casefold().strip() != key):
            return True
    return False


def _lower_cap(cap: str | None, to: str = "Medium") -> str:
    order = {"High": 2, "Medium": 1, "Low": 0}
    cur = cap or "High"
    return cur if order[cur] <= order[to] else to


def broaden_search(state: dict[str, Any]) -> dict:
    """N10: the fixed broadening ladder (UT-BRD-01…03). Writes no message (ISS-03)."""
    attempts = int(state.get("broaden_attempts") or 0)
    level = attempts + 1
    if level > MAX_BROADEN:
        return {"warnings": [RunIssue(code="BROADEN_LIMIT", message="Broadening limit already reached")]}
    plan: SearchPlan | None = state.get("search_plan")
    if plan is None:
        country, _ = _country(state)
        plan = build_plan(state.get("role") or "", None, state.get("location"), country)
    warnings: list[RunIssue] = []
    assumptions: list[str] = []
    out: dict[str, Any] = {}

    if level == 1:
        extra = _unique(list(plan.alternate_titles), LEVEL1_EXTRA_VARIANTS, exclude=plan.title_variants)
        if len(extra) < LEVEL1_EXTRA_VARIANTS:
            extra += _deterministic_variants(state.get("role") or plan.title_variants[0],
                                             plan.title_variants + extra)[: LEVEL1_EXTRA_VARIANTS - len(extra)]
        new_plan = plan.model_copy(update={
            "title_variants": plan.title_variants + extra,
            "alternate_titles": [a for a in plan.alternate_titles if a not in extra],
            "title_only": False,
            "date_range": BROADEN_WINDOW_DAYS,
            "broaden_level": 1,
        })
    else:
        loc = plan.location
        new_loc, geo_warnings, geo_assumptions = _widen_target(loc, state)
        if new_loc == loc:
            # Already country-wide: a last pass with the broadened plan, nothing to widen.
            new_plan = plan.model_copy(update={"title_only": False, "date_range": BROADEN_WINDOW_DAYS,
                                               "broaden_level": 2})
        else:
            # Never widen the area on our own: ask first (interrupt #2). Pure computation above,
            # so the node can safely re-run from its first line on resume.
            decision, qa, issues = _ask_to_widen(state, loc or "", new_loc, level)
            warnings += issues
            if decision == "cancel":
                return {"execution_status": "cancelled", "questions_and_answers": qa, "warnings": warnings}
            if decision != "widen":
                n = int(state.get("relevant_count") or 0)
                warnings.append(RunIssue(code="AREA_KEPT",
                                         message=f"Kept the search to {loc} as you asked; "
                                                 f"{n} relevant posting{'' if n == 1 else 's'} found there"))
                return {"widen_declined": True, "broaden_attempts": MAX_BROADEN,
                        "questions_and_answers": qa, "warnings": warnings,
                        "assumptions_made": [f"Search kept to {loc} (you chose not to widen)"]}
            out["questions_and_answers"] = qa
            warnings += geo_warnings
            assumptions += geo_assumptions
            new_plan = plan.model_copy(update={
                "location": new_loc,
                "widened_from": loc,
                "title_only": False,
                "date_range": BROADEN_WINDOW_DAYS,
                "broaden_level": 2,
            })
            out["confidence_cap"] = _lower_cap(state.get("confidence_cap"))

    new_plan = SearchPlan.model_validate(new_plan.model_dump())
    out.update({
        "search_plan": new_plan,
        "search_plans_used": [new_plan],
        "broaden_attempts": level,
        "search_attempt": int(state.get("search_attempt") or 1) + 1,
        "fetch_turns_this_pass": 0,
    })
    if warnings:
        out["warnings"] = warnings
    if assumptions:
        out["assumptions_made"] = assumptions
    return out


def _widen_target(loc: str | None, state: dict[str, Any]) -> tuple[str | None, list[RunIssue], list[str]]:
    """Pure: the area a level-2 pass *would* search (None = country-wide), with its notes."""
    if loc is None:
        return None, [], []
    warnings: list[RunIssue] = []
    assumptions: list[str] = []
    region = _region_from_relevant(state)
    if _is_region_level(loc, state) or (region and region.casefold() == loc.casefold()):
        warnings.append(RunIssue(code="GEO_WIDENED_TO_COUNTRY",
                                 message=f"{loc} is already region-level; searched country-wide (you agreed)"))
        return None, warnings, assumptions
    if region:
        new_loc: str | None = region
    elif state.get("parent_region"):
        new_loc = str(state["parent_region"])
        assumptions.append(f"Search widened to {new_loc}, taken as the region containing {loc} (you agreed)")
    else:
        warnings.append(RunIssue(code="GEO_WIDENED_TO_COUNTRY",
                                 message=f"No parent region known for {loc}; searched country-wide (you agreed)"))
        return None, warnings, assumptions
    warnings.append(RunIssue(code="GEO_WIDENED", message=f"Searched {new_loc} (widened from {loc}, you agreed)"))
    return new_loc, warnings, assumptions


_YES = re.compile(r"(?i)^\s*(?:y|yes|yeah|yep|sure|ok|okay|widen|go ahead|please do)\b")
_NO = re.compile(r"(?i)^\s*(?:n|no|nope|keep|don'?t|do not)\b")


def widen_question(state: dict[str, Any], loc: str, new_loc: str | None, level: int) -> ClarificationInterrupt:
    """Pure: the 'may I widen the area?' interrupt payload."""
    thread_id = state.get("thread_id") or ""
    wider = new_loc or COUNTRY_NAMES.get(state.get("country") or "", "the whole country")
    n = int(state.get("relevant_count") or 0)
    text = (f"I found only {n} relevant posting{'' if n == 1 else 's'} in {loc}. "
            f"Should I also search all of {wider}?")
    q = ClarifyingQuestion(id="q1", text=text[:200], reason_code="WIDEN_AREA",
                           options=[f"Yes, search all of {wider}"[:60], f"No, keep {loc} only"[:60]],
                           default_assumption=f"Keep {loc} only"[:120])
    echo = RequestEcho(role=state.get("role"), location=state.get("location"), country=state.get("country"),
                       seniority=state.get("seniority"), work_mode=state.get("work_mode"),
                       requested_currency=state.get("requested_currency"), budget_note=state.get("budget_note"))
    return ClarificationInterrupt(kind="widen_area", thread_id=thread_id, nonce=f"{thread_id}:widen:{level}",
                                  attempt=1, request_echo=echo, questions=[q])


def _ask_to_widen(state: dict[str, Any], loc: str, new_loc: str | None, level: int
                  ) -> tuple[str, list[QAPair], list[RunIssue]]:
    """Interrupt and read the answer -> ("widen" | "keep" | "cancel", qa, warnings)."""
    payload = widen_question(state, loc, new_loc, level)
    q = payload.questions[0]
    resume: Any = interrupt(payload.model_dump())
    issues: list[RunIssue] = []
    try:
        r = ClarificationResume.model_validate(resume)
        if r.nonce != payload.nonce:
            raise ValueError("nonce mismatch")
        action, answer = r.action, (r.answers.get("q1") or "").strip()
    except (ValidationError, ValueError, TypeError):
        action, answer = "skip", ""
        issues.append(RunIssue(code="INVALID_RESUME", message="Invalid answer to the widen question; kept the area"))
    wider = (new_loc or "").casefold()
    yes = (action == "answer" and bool(answer) and not _NO.match(answer)
           and (bool(_YES.match(answer)) or (bool(wider) and wider in answer.casefold())))
    decision = "cancel" if action == "cancel" else ("widen" if yes else "keep")
    qa = [QAPair(question=q.text, answer=answer if action == "answer" else "", answered=bool(answer),
                 default_applied=None if answer or action == "cancel" else q.default_assumption,
                 question_id="q1", attempt=1)]
    return decision, qa, issues


# -----------------------------------------------------------------------------
# Optional pause: the user approves or edits the search plan before any fetch
# -----------------------------------------------------------------------------
PLAN_WINDOWS = (30, 60)   # first-pass windows the user may pick (90 is reserved for broadening)


def _plan_location(plan: SearchPlan) -> str:
    return plan.location or COUNTRY_NAMES.get(plan.country, plan.country)


def plan_question(state: dict[str, Any], plan: SearchPlan) -> ClarificationInterrupt:
    """Pure: the 'here is my search plan' interrupt payload (3 questions: titles, area, window)."""
    thread_id = state.get("thread_id") or ""
    titles = "; ".join(plan.title_variants)
    loc = _plan_location(plan)
    qs = [
        ClarifyingQuestion(id="q1", text=f"Job titles to search: {titles}. Edit the list (separate with ;) or leave it."[:200],
                           reason_code="PLAN_TITLES", default_assumption="Keep these titles"),
        ClarifyingQuestion(id="q2", text=f"Area: {loc}. Search somewhere else?"[:200], reason_code="PLAN_AREA",
                           default_assumption=f"Keep {loc}"[:120]),
        ClarifyingQuestion(id="q3", text=f"How recent: postings from the last {plan.date_range} days. Change it?",
                           reason_code="PLAN_WINDOW", options=[f"{d} days" for d in PLAN_WINDOWS],
                           default_assumption=f"Keep {plan.date_range} days"),
    ]
    echo = RequestEcho(role=state.get("role"), location=state.get("location"), country=state.get("country"),
                       seniority=state.get("seniority"), work_mode=state.get("work_mode"),
                       requested_currency=state.get("requested_currency"), budget_note=state.get("budget_note"))
    return ClarificationInterrupt(kind="plan_review", thread_id=thread_id, nonce=f"{thread_id}:plan:1",
                                  attempt=1, request_echo=echo, questions=qs)


def apply_plan_edits(plan: SearchPlan, answers: dict[str, str]) -> tuple[SearchPlan, list[str]]:
    """Pure: apply the user's edits; anything unusable is ignored and the original kept. Returns (plan, changes)."""
    upd: dict[str, Any] = {}
    changes: list[str] = []
    raw = (answers.get("q1") or "").strip()
    if raw:
        titles = _unique([t for t in re.split(r"[;,\n]", raw) if t.strip()], MAX_TITLE_VARIANTS)
        if titles and titles != plan.title_variants:
            upd["title_variants"] = titles
            changes.append("titles: " + "; ".join(titles))
    loc = re.sub(r"\s+", " ", answers.get("q2") or "").strip()[:80]
    if loc and loc.casefold() != _plan_location(plan).casefold():
        upd["location"] = loc
        changes.append(f"area: {loc}")
    m = re.search(r"\d+", answers.get("q3") or "")
    if m and int(m.group()) in PLAN_WINDOWS and int(m.group()) != plan.date_range:
        upd["date_range"] = int(m.group())
        changes.append(f"window: last {m.group()} days")
    if not upd:
        return plan, []
    return SearchPlan.model_validate(plan.model_copy(update=upd).model_dump()), changes


def review_plan(state: dict[str, Any]) -> dict:
    """Optional pause (opt-in per run: `review_plan`): approve / edit / cancel the plan before fetching."""
    plan: SearchPlan | None = state.get("search_plan")
    if not state.get("review_plan") or plan is None:
        return {}
    payload = plan_question(state, plan)
    resume: Any = interrupt(payload.model_dump())          # nothing side-effecting above (safe re-run)
    issues: list[RunIssue] = []
    try:
        r = ClarificationResume.model_validate(resume)
        if r.nonce != payload.nonce:
            raise ValueError("nonce mismatch")
        action, answers = r.action, dict(r.answers)
    except (ValidationError, ValueError, TypeError):
        action, answers = "skip", {}
        issues.append(RunIssue(code="INVALID_RESUME", message="Invalid answer to the search-plan review; kept the plan"))
    qa = [QAPair(question=q.text, answer=(answers.get(q.id) or "").strip(), answered=bool((answers.get(q.id) or "").strip()),
                 default_applied=None if (answers.get(q.id) or "").strip() or action == "cancel" else q.default_assumption,
                 question_id=q.id, attempt=1) for q in payload.questions]
    if action == "cancel":
        return {"execution_status": "cancelled", "questions_and_answers": qa, "warnings": issues}
    new_plan, changes = apply_plan_edits(plan, answers if action == "answer" else {})
    out: dict[str, Any] = {"questions_and_answers": qa, "plan_reviewed": True}
    if changes:
        out.update({"search_plan": new_plan, "search_plans_used": [new_plan],
                    "assumptions_made": ["Search plan edited by you: " + ", ".join(changes)]})
        issues.append(RunIssue(code="PLAN_EDITED", message="You edited the search plan: " + ", ".join(changes)))
    if issues:
        out["warnings"] = issues
    return out
