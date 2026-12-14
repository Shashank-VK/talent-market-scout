"""N12 `write_brief`: narrative, assembly, validation and number audit (PRD §4.2 N12, §4.8).

Step 1: 0 relevant postings → template narrative, no LLM call; else `BriefNarrative` via
`call_structured` over a sanitised `AnalyticsForLLM` view inside `<analytics_data>` (ISS-09).
Step 2: assemble `MarketBrief` — figures, recommendations and the outlook label come from analytics.
Step 3: validators + typed number audit (§4.8F) + recommendation equality.
Step 4: at most 2 LLM attempts (B1); fields still failing get template text + `NARRATIVE_TEMPLATE_USED`.
Never crashes: a final validation failure swaps in the template narrative.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from scout.analysis.audit import audit_texts, check_recommendations
from scout.constants import (
    COUNTRY_NAMES,
    FIRST_PASS_WINDOW_DAYS,
    MAX_ALT_TITLES,
    NARRATIVE_ATTEMPTS,
    RATIONALE_MAX_CHARS,
    REASON_MAX_CHARS,
    STATEMENT_MAX_CHARS,
    SUMMARY_MAX_CHARS,
    THIN_DATA_N,
    THIN_PREFIX,
)
from scout.llm import call_structured
from scout.nodes.aggregate import is_widened, source_info
from scout.progress import emit
from scout.prompts import load_prompt
from scout.render.markdown import format_money
from scout.schemas import (
    BriefNarrative,
    Funnel,
    HiringOutlook,
    Insight,
    MarketAnalytics,
    MarketBrief,
    Metric,
    Recommendations,
    RequestEcho,
    RunIssue,
    RunNotes,
    SalaryBand,
    SearchPlan,
    SearchScope,
    count_sentences,
)
from scout.tools.sources import data_source_for

SANITISED_MAX_CHARS = 80
F_SUMMARY, F_REASON, F_RATIONALE = "summary", "outlook_reason", "recommendation_rationale"
STATEMENT_PREFIX = "statements."

# =============================================================================
# Sanitising strings that came from postings (ISS-09, EC-37, UT-WB-02)
# =============================================================================
_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏‪-‮⁦-⁩﻿]")
_URL = re.compile(r"(?i)\b(?:https?://|ftp://|www\.)\S+|\b\S+\.(?:com|net|org|io|ai|co|in)/\S*")
_INSTRUCTION = re.compile(
    r"(?i)\b(?:ignore|disregard|forget|override|bypass)\b"
    r"(?:\s+(?:all|any|every|the|previous|prior|above|earlier|your|these|those|of|my))*"
    r"(?:\s+(?:rules?|instructions?|prompts?|messages?|directions?|guidelines?|context))?"
    r"|\b(?:system|assistant|user|developer|human|tool)\s*:"
    r"|\bsystem\s+(?:prompt|message)s?\b|\byou\s+are\s+now\b|\bact\s+as\b|\bnew\s+instructions?\b"
    r"|\bjailbreak\b|\bprompt\s+injection\b")


def sanitise(text: Any, limit: int = SANITISED_MAX_CHARS) -> str:
    """Control chars, URLs and instruction-like phrases removed; angle brackets dropped; ≤ 80 chars."""
    t = _CTRL.sub(" ", str(text or ""))
    t = _URL.sub(" ", t)
    t = _INSTRUCTION.sub(" ", t)
    t = t.replace("<", " ").replace(">", " ").replace("`", "'")
    t = re.sub(r"\s+", " ", t).strip(" -–—|:;,./\\")
    return t[:limit].strip()


class AnalyticsForLLM(BaseModel):
    """The model-visible view of the analytics: numbers plus sanitised posting strings (N12 Reads)."""
    request: dict[str, Any]
    search_scope: dict[str, Any]
    funnel: dict[str, Any]
    recency: dict[str, Any]
    employers: dict[str, Any]
    salary: dict[str, Any]
    skills: dict[str, Any]
    seniority: dict[str, Any]
    outlook: dict[str, Any]
    insights: list[dict[str, Any]]
    recommendations: dict[str, Any]


def analytics_view(state: dict[str, Any], a: MarketAnalytics, scope: SearchScope) -> AnalyticsForLLM:
    """Build `AnalyticsForLLM`; every string that came from a posting goes through `sanitise`."""
    d, r, e, s, k, o = a.demand, a.recency, a.employers, a.salary, a.skills, a.outlook
    band = None
    if not s.insufficient and None not in (s.p25, s.median, s.p75):
        band = {"currency": s.currency, "period": "year", "p25": s.p25, "median": s.median, "p75": s.p75,
                "n_used": s.n_used}
    return AnalyticsForLLM(
        request={"role": sanitise(state.get("role")), "location": sanitise(state.get("location")),
                 "country": state.get("country"), "seniority": state.get("seniority"),
                 "work_mode": state.get("work_mode")},
        search_scope={"searched_location": sanitise(scope.searched_location), "widened": scope.widened,
                      "date_window_days": scope.date_window_days},
        funnel={"retrieved": d.retrieved, "unique": d.unique, "screened": d.screened, "relevant": d.relevant,
                "source_total": d.source_total, "source_total_scope": sanitise(d.source_total_scope, 160)
                if d.source_total_scope else None},
        recency={"median_age_days": r.median_age_days, "share_within_7d_percent": r.share_within_7d,
                 "n_dated": r.n_dated, "n_unknown": r.n_unknown, "stale_share_percent": r.stale_share,
                 "insufficient": r.insufficient},
        employers={"top_direct": [{"name": sanitise(x.name), "postings": x.count, "share_percent": x.share}
                                  for x in e.top_direct],
                   "distinct_direct_employers": e.distinct_direct_employers,
                   "top1_share_percent": e.top1_share, "agency_share_percent": e.agency_share,
                   "undisclosed_share_percent": e.undisclosed_share},
        salary={"currency": s.currency, "band": band, "n_disclosed": s.n_disclosed,
                "disclosure_percent": s.disclosure_pct, "n_used": s.n_used, "insufficient": s.insufficient},
        skills={"top": [{"name": sanitise(x.name), "postings": x.count, "share_percent": x.share} for x in k.top],
                "scope_n": k.scope_n, "top_skills_for_jd": [sanitise(x) for x in k.top_skills_for_jd]},
        seniority={"distribution": a.seniority.distribution, "requested": a.seniority.requested},
        outlook={"label": o.label, "rule_row": o.row, "confidence": o.confidence, "n": o.n,
                 "stale_percent": o.stale, "direct_employers": o.direct_employers,
                 "agency_share_percent": o.agency_share, "scarce": o.scarce, "fetch_stopped": o.fetch_stopped},
        insights=[{"id": sk.id, "dimension": sk.dimension, "confidence": sk.confidence,
                   "posting_count": sk.posting_count,
                   "metrics": [{"name": sanitise(m.name), "value": sanitise(m.value) if isinstance(m.value, str)
                                else m.value, "unit": m.unit} for m in sk.metrics],
                   "caveat": sk.caveat} for sk in a.insight_skeletons],
        recommendations={"suggested_title": sanitise(a.suggested_title),
                         "suggested_title_postings": a.suggested_title_count,
                         "alternative_titles": [{"title": sanitise(t.title), "postings": t.posting_count}
                                                for t in a.alternative_titles[:MAX_ALT_TITLES]]},
    )


def thin_prefix(n: int) -> str | None:
    return THIN_PREFIX.format(n=n) if n < THIN_DATA_N else None


def build_messages(state: dict[str, Any], a: MarketAnalytics, scope: SearchScope) -> list[BaseMessage]:
    """System prompt + the view inside `<analytics_data>` + the ids to write (N12 step 1)."""
    view = analytics_view(state, a, scope)
    ids = ", ".join(sk.id for sk in a.insight_skeletons)
    lines = ["<analytics_data>", json.dumps(view.model_dump(), ensure_ascii=False, default=str),
             "</analytics_data>", "",
             f"Write one statement for each of these insight ids: {ids}.",
             f"The hiring outlook label is fixed: {a.outlook.label} (rule row {a.outlook.row})."]
    prefix = thin_prefix(a.demand.relevant)
    if prefix:
        lines.append(f'The outlook_reason must start exactly with: "{prefix}"')
    return [SystemMessage(content=load_prompt("brief")), HumanMessage(content="\n".join(lines))]


# =============================================================================
# Texts: narrative fields, templates, checks
# =============================================================================
@dataclass
class Texts:
    summary: str
    statements: dict[str, str] = field(default_factory=dict)
    outlook_reason: str = ""
    rationale: str = ""

    def by_field(self) -> dict[str, str]:
        out = {F_SUMMARY: self.summary, F_REASON: self.outlook_reason, F_RATIONALE: self.rationale}
        out.update({STATEMENT_PREFIX + k: v for k, v in self.statements.items()})
        return out

    def as_narrative(self) -> BriefNarrative:
        return BriefNarrative(summary=self.summary, statements=dict(self.statements),
                              outlook_reason=self.outlook_reason, recommendation_rationale=self.rationale)


def enforce_prefix(reason: str, n: int) -> str:
    """S1: with n < 10 the outlook reason starts with the thin-data prefix (prepended if missing)."""
    r = " ".join((reason or "").split())
    prefix = thin_prefix(n)
    if prefix is None or r.startswith(prefix):
        return r
    return f"{prefix}; {r}" if r else prefix


def from_narrative(narr: BriefNarrative, n: int) -> Texts:
    return Texts(summary=(narr.summary or "").strip(),
                 statements={k: (v or "").strip() for k, v in narr.statement_map().items()},
                 outlook_reason=enforce_prefix(narr.outlook_reason, n),
                 rationale=(narr.recommendation_rationale or "").strip())


def _place(state: dict[str, Any]) -> str:
    country = COUNTRY_NAMES.get((state.get("country") or "").lower(), "")
    loc = state.get("location")
    return ", ".join(x for x in (loc, country) if x) or "the requested market"


def _summary_ok(text: str) -> bool:
    return 0 < len(text) <= SUMMARY_MAX_CHARS and 2 <= count_sentences(text) <= 3


def template_texts(state: dict[str, Any], a: MarketAnalytics) -> Texts:
    """Deterministic narrative (no LLM): used for 0 relevant postings and for failing fields."""
    n = a.demand.relevant
    o = a.outlook
    role = a.suggested_title or state.get("role") or "the role"
    if n == 0:
        summary = (f"No relevant postings were found for {state.get('role') or role} in {_place(state)}. "
                   f"The brief therefore has no figures, and the {o.label} outlook is directional only.")
    else:
        summary = (f"The search found {n} relevant postings for {role} from "
                   f"{a.employers.distinct_direct_employers} direct employers. "
                   f"The hiring outlook is {o.label} with {o.confidence} confidence.")
        s = a.salary
        if not s.insufficient and s.median is not None:
            summary += f" Advertised pay has a median of {format_money(s.median, s.currency)} a year."
    if not _summary_ok(summary):
        summary = ("This brief summarises the relevant job postings that were found. "
                   "See the insights below for the figures and their confidence.")
    if n == 0:
        rationale = ("No postings were available, so the requested role is suggested as the title and no salary "
                     "band or skills can be recommended.")
    else:
        parts = ["The title is the most common one among the relevant postings" if a.suggested_title_count
                 else "The title follows the request because posting titles varied"]
        parts.append("the salary band is computed from disclosed pay" if not a.salary.insufficient
                     else "too few postings disclosed usable pay for a band")
        parts.append("the skills are those most often requested")
        rationale = "; ".join(parts) + "."
    return Texts(summary=summary,
                 statements={sk.id: sk.template_statement for sk in a.insight_skeletons},
                 outlook_reason=enforce_prefix(o.reason_template, n)[:REASON_MAX_CHARS],
                 rationale=rationale[:RATIONALE_MAX_CHARS])


def check_texts(texts: Texts, a: MarketAnalytics, run_year: int) -> dict[str, list[str]]:
    """Field → issues: validators (sentences, one line, lengths, ids, thin prefix) + typed number audit."""
    issues: dict[str, list[str]] = {}

    def add(f: str, msg: str) -> None:
        issues.setdefault(f, []).append(f"{f}: {msg}")

    if not texts.summary:
        add(F_SUMMARY, "empty")
    else:
        if len(texts.summary) > SUMMARY_MAX_CHARS:
            add(F_SUMMARY, f"longer than {SUMMARY_MAX_CHARS} characters")
        k = count_sentences(texts.summary)
        if not 2 <= k <= 3:
            add(F_SUMMARY, f"must be 2-3 sentences, got {k}")
    for sk in a.insight_skeletons:
        f = STATEMENT_PREFIX + sk.id
        st = texts.statements.get(sk.id, "")
        if not st:
            add(f, "missing statement")
        elif len(st) > STATEMENT_MAX_CHARS:
            add(f, f"longer than {STATEMENT_MAX_CHARS} characters")
    r = texts.outlook_reason
    if not r.strip() or "\n" in r:
        add(F_REASON, "must be one non-empty line")
    elif len(r) > REASON_MAX_CHARS:
        add(F_REASON, f"longer than {REASON_MAX_CHARS} characters")
    prefix = thin_prefix(a.demand.relevant)
    if prefix and not r.startswith(prefix):
        add(F_REASON, "missing the thin-data prefix")
    if not texts.rationale:
        add(F_RATIONALE, "empty")
    elif len(texts.rationale) > RATIONALE_MAX_CHARS:
        add(F_RATIONALE, f"longer than {RATIONALE_MAX_CHARS} characters")
    known = {STATEMENT_PREFIX + sk.id for sk in a.insight_skeletons} | {F_SUMMARY, F_REASON, F_RATIONALE}
    texts_to_audit = {f: t for f, t in texts.by_field().items() if f in known}
    for issue in audit_texts(texts_to_audit, a, run_year):
        f = issue.split(": ", 1)[0]
        issues.setdefault(f, []).append(issue)
    return issues


def swap_failing(texts: Texts, template: Texts, failing: set[str]) -> Texts:
    """Template text for the failing fields only (N12 step 4)."""
    statements = dict(texts.statements)
    for f in failing:
        if f.startswith(STATEMENT_PREFIX):
            sid = f[len(STATEMENT_PREFIX):]
            statements[sid] = template.statements.get(sid, statements.get(sid, ""))
    return replace(texts,
                   summary=template.summary if F_SUMMARY in failing else texts.summary,
                   statements=statements,
                   outlook_reason=template.outlook_reason if F_REASON in failing else texts.outlook_reason,
                   rationale=template.rationale if F_RATIONALE in failing else texts.rationale)


# =============================================================================
# Assembly
# =============================================================================
def search_scope(state: dict[str, Any]) -> SearchScope:
    plan: SearchPlan | None = state.get("search_plan")
    country = COUNTRY_NAMES.get((state.get("country") or "").lower(), (state.get("country") or "").upper())
    requested = state.get("location")
    searched = (plan.location if plan else requested) or country or None
    return SearchScope(requested_location=requested, searched_location=searched, widened=is_widened(state),
                       date_window_days=plan.date_range if plan else FIRST_PASS_WINDOW_DAYS)


def key_numbers(a: MarketAnalytics) -> list[Metric]:
    """Python-rendered headline figures (§4.8 `key_numbers`, B12)."""
    n = a.demand.relevant
    s, r = a.salary, a.recency
    out = [Metric(name="Relevant postings", value=n, unit="postings")]
    if not s.insufficient and None not in (s.p25, s.median, s.p75):
        out += [Metric(name="Median pay", value=s.median, unit="currency_per_year"),
                Metric(name="P25 pay", value=s.p25, unit="currency_per_year"),
                Metric(name="P75 pay", value=s.p75, unit="currency_per_year")]
    if n:
        out.append(Metric(name="Pay disclosed", value=s.disclosure_pct, unit="percent"))
    if not r.insufficient and r.share_within_7d is not None:
        out.append(Metric(name="Posted in the last 7 days", value=r.share_within_7d, unit="percent"))
    if n:
        out.append(Metric(name="Direct employers", value=a.employers.distinct_direct_employers, unit="employers"))
    return out


def recommendations(a: MarketAnalytics, rationale: str) -> Recommendations:
    """Copied from analytics; the LLM supplies only the rationale (§4.8 Recommendations)."""
    s = a.salary
    band = note = None
    if not s.insufficient and None not in (s.p25, s.median, s.p75):
        band = SalaryBand(currency=s.currency, p25=s.p25, median=s.median, p75=s.p75, n_used=s.n_used)
    else:
        note = (f"Not enough usable salaries: {s.n_disclosed} of {s.n_relevant} disclosed, "
                f"{s.n_used} usable after cleaning")
    return Recommendations(suggested_job_title=a.suggested_title,
                           suggested_job_title_posting_count=a.suggested_title_count,
                           recommended_salary_band=band, salary_band_note=note,
                           top_skills_for_jd=list(a.skills.top_skills_for_jd),
                           alternative_titles=list(a.alternative_titles[:MAX_ALT_TITLES]), rationale=rationale)


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(x for x in items if x))


def run_notes(state: dict[str, Any], a: MarketAnalytics, scope: SearchScope, warnings: list[RunIssue],
              models: list[str]) -> RunNotes:
    d = a.demand
    return RunNotes(
        questions_and_answers=list(state.get("questions_and_answers") or []),
        postings_analysed=d.relevant,
        assumptions_made=_dedupe(list(state.get("assumptions_made") or [])),
        funnel=Funnel(retrieved=d.retrieved, unique=d.unique, duplicates_removed=d.duplicates_removed,
                      missing_id_removed=d.missing_id_removed, multi_location_merged=d.multi_location_merged,
                      screened=d.screened, relevant=d.relevant, source_total=d.source_total,
                      source_total_scope=d.source_total_scope),
        search_plans_used=list(state.get("search_plans_used") or []),
        search_scope=scope,
        broaden_attempts=max(0, min(2, int(state.get("broaden_attempts") or 0))),
        api_calls=int(state.get("api_calls_used") or 0),
        http_requests=sum(int(r.http_attempts or 0) for r in (state.get("fetch_log") or [])),
        salary_exclusions={k: v for k, v in a.salary.exclusions.items() if v},
        batch_errors=len(state.get("batch_errors") or []),
        warnings=list(state.get("warnings") or []) + warnings,
        errors=list(state.get("errors") or []),
        currency_note=a.salary.currency_note,
        budget_note=state.get("budget_note"),
        models_used=_dedupe(list(state.get("models_used") or []) + models),
        date_window_days=scope.date_window_days,
        thread_id=str(state.get("thread_id") or ""),
    )


def assemble(state: dict[str, Any], a: MarketAnalytics, texts: Texts, warnings: list[RunIssue],
             models: list[str]) -> MarketBrief:
    """N12 step 2; raises ValidationError when a field breaks the schema."""
    scope = search_scope(state)
    insights = [Insight(id=sk.id, dimension=sk.dimension, statement=texts.statements.get(sk.id) or sk.template_statement,
                        confidence=sk.confidence, confidence_reason=sk.confidence_reason,
                        posting_count=sk.posting_count, metrics=list(sk.metrics),
                        evidence_posting_ids=list(sk.evidence_posting_ids), caveat=sk.caveat)
                for sk in a.insight_skeletons]
    source_name, _ = source_info()
    brief = MarketBrief(
        generated_at=state.get("run_timestamp") or datetime.now(timezone.utc),
        request=RequestEcho(role=state.get("role"), location=state.get("location"), country=state.get("country"),
                            seniority=state.get("seniority"), work_mode=state.get("work_mode"),
                            requested_currency=state.get("requested_currency"),
                            budget_note=state.get("budget_note")),
        search_scope=scope,
        summary=texts.summary,
        key_numbers=key_numbers(a),
        insights=insights,
        recommendations=recommendations(a, texts.rationale),
        hiring_outlook=HiringOutlook(label=a.outlook.label, reason=texts.outlook_reason),
        run_notes=run_notes(state, a, scope, warnings, models),
        data_source=data_source_for(source_name),
    )
    return MarketBrief.model_validate(brief.model_dump())


# =============================================================================
# Node
# =============================================================================
def _run_year(state: dict[str, Any]) -> int:
    ts = state.get("run_timestamp")
    return ts.year if isinstance(ts, datetime) else datetime.now(timezone.utc).year


def write_brief(state: dict[str, Any]) -> dict:
    """N12: narrative (≤ 2 LLM attempts) → assemble → validate/audit → template swap. Never raises."""
    a: MarketAnalytics | None = state.get("analytics")
    if a is None:
        return {"market_brief": None, "narrative": None, "narrative_attempts": 0, "audit_issues": [],
                "errors": [RunIssue(code="BRIEF_FAILED", message="No analytics to write a brief from")]}
    emit("write_brief", message="Writing the brief")
    n = a.demand.relevant
    year = _run_year(state)
    template = template_texts(state, a)
    warnings: list[RunIssue] = []
    models: list[str] = []
    audit_log: list[str] = []
    attempts = 0
    texts = template
    narrative: BriefNarrative | None = None

    if n > 0:
        messages = build_messages(state, a, search_scope(state))
        best: tuple[Texts, dict[str, list[str]]] | None = None
        for i in range(NARRATIVE_ATTEMPTS):
            try:
                res = call_structured(BriefNarrative, messages, node="brief")
            except Exception as e:  # noqa: BLE001 - StructuredOutputFailed, LLMUnavailable, network
                warnings.append(RunIssue(code="LLM_UNAVAILABLE",
                                         message=f"Narrative model failed ({type(e).__name__})"))
                break
            attempts += 1
            models.append(res.model)
            if res.fallback_used:
                warnings.append(RunIssue(code="FALLBACK_MODEL_USED",
                                         message=f"Brief narrative written by the fallback model {res.model}"))
            narrative = res.value
            cand = from_narrative(res.value, n)
            issues = check_texts(cand, a, year)
            flat = [x for v in issues.values() for x in v]
            audit_log += [f"attempt {i + 1}: {x}" for x in flat]
            if best is None or len(issues) <= len(best[1]):
                best = (cand, issues)
            if not issues:
                break
            messages = messages + [
                AIMessage(content=res.value.model_dump_json()),
                HumanMessage(content="Your draft failed these checks:\n- " + "\n- ".join(flat)
                             + "\nRewrite every field. Use words instead of numbers, or copy a number exactly "
                               "from the analytics JSON."),
            ]
        if best is None:
            warnings.append(RunIssue(code="NARRATIVE_TEMPLATE_USED",
                                     message="Narrative written from a template (the model gave no usable text)"))
        else:
            texts, issues = best
            if issues:
                texts = swap_failing(texts, template, set(issues))
                warnings.append(RunIssue(code="NARRATIVE_TEMPLATE_USED",
                                         message="Template text used for: " + ", ".join(sorted(issues))))
    else:
        narrative = template.as_narrative()

    try:
        brief = assemble(state, a, texts, warnings, models)
        recs = check_recommendations(brief.recommendations, a)
        if recs:
            audit_log += recs
            raise ValueError("; ".join(recs))
    except (ValidationError, ValueError) as e:
        warnings.append(RunIssue(code="NARRATIVE_TEMPLATE_USED",
                                 message=f"Final validation failed ({str(e)[:120]}); template narrative used"))
        try:
            texts = template
            brief = assemble(state, a, template, warnings, models)
        except (ValidationError, ValueError) as e2:
            return {"market_brief": None, "narrative": narrative, "narrative_attempts": attempts,
                    "audit_issues": audit_log, "warnings": warnings, "models_used": models,
                    "errors": [RunIssue(code="BRIEF_INVALID", message=f"Brief failed validation: {str(e2)[:200]}")]}

    out: dict[str, Any] = {"narrative": narrative or texts.as_narrative(), "narrative_attempts": attempts,
                           "audit_issues": audit_log, "market_brief": brief}
    if warnings:
        out["warnings"] = warnings
    if models:
        out["models_used"] = models
    return out
