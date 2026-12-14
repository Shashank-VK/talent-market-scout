"""N4 `plan_search` and N10 `broaden_search` (PRD §4.2, §3.3 Scenario C).

The LLM drafts title variants only; Python owns every number in the plan (ISS-01).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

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
from scout.schemas import PlanDraft, RunIssue, SearchPlan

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
        new_loc: str | None
        widened_from: str | None = plan.widened_from
        if loc is None:
            new_loc = None                      # already country-wide: stays country-wide
        else:
            region = _region_from_relevant(state)
            if _is_region_level(loc, state) or (region and region.casefold() == loc.casefold()):
                new_loc = None
                warnings.append(RunIssue(code="GEO_WIDENED_TO_COUNTRY",
                                         message=f"{loc} is already region-level; searched country-wide"))
            elif region:
                new_loc = region
            elif state.get("parent_region"):
                new_loc = str(state["parent_region"])
                assumptions.append(f"Search widened to {new_loc}, taken as the region containing {loc}")
            else:
                new_loc = None
                warnings.append(RunIssue(code="GEO_WIDENED_TO_COUNTRY",
                                         message=f"No parent region known for {loc}; searched country-wide"))
            widened_from = loc
            if new_loc:
                warnings.append(RunIssue(code="GEO_WIDENED", message=f"Searched {new_loc} (widened from {loc})"))
        new_plan = plan.model_copy(update={
            "location": new_loc,
            "widened_from": widened_from,
            "title_only": False,
            "date_range": BROADEN_WINDOW_DAYS,
            "broaden_level": 2,
        })
        if new_loc != loc:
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
