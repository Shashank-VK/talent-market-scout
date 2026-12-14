"""N11 `aggregate`: every number in the brief, computed by Python (PRD §4.2 N11, §4.6, §4.7).

R = unique postings labelled `relevant`. Each metric call is wrapped: an exception sets that
metric to "insufficient" with a `METRIC_FAILED` warning and the others still compute.
One `InsightSkeleton` per dimension carries confidence (table + caps), metrics, evidence ids,
caveat and a deterministic template sentence used when the LLM text fails.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

from scout.analysis.confidence import (
    apply_caps,
    compensation_confidence,
    demand_confidence,
    employers_confidence,
    recency_confidence,
    skills_caveat,
    skills_confidence,
)
from scout.analysis.dedupe import _BRACKETS, _REQ_CODE, _TITLE_NOISE, norm_title
from scout.analysis.demand import compute_demand
from scout.analysis.employers import compute_employers
from scout.analysis.outlook import compute_outlook
from scout.analysis.recency import compute_recency
from scout.analysis.salary import compute_salary
from scout.analysis.seniority import LEVELS, compute_seniority, fallback_note
from scout.analysis.skills import compute_skills
from scout.constants import (
    CONF_HIGH_N,
    CONF_MED_N,
    COUNTRY_CURRENCY,
    FIRST_PASS_WINDOW_DAYS,
    MAX_ALT_TITLES,
    MAX_BROADEN,
    MAX_EVIDENCE_IDS,
    OUTLOOK_CAVEAT,
    REASON_MAX_CHARS,
    SENIORITY_MIN_N,
    STATEMENT_MAX_CHARS,
    SUGGESTED_TITLE_MIN_COUNT,
    TOP_EMPLOYERS_N,
    TOP_SKILLS_N,
)
from scout.progress import emit
from scout.render.markdown import format_money
from scout.schemas import (
    AltTitle,
    Confidence,
    DemandStats,
    EmployerStats,
    InsightSkeleton,
    MarketAnalytics,
    Metric,
    OutlookResult,
    Posting,
    PostingLabel,
    RecencyStats,
    RunIssue,
    SalaryStats,
    SearchPlan,
    SeniorityStats,
    SkillStats,
)

T = TypeVar("T")

SOURCE_LABELS: dict[str, str] = {"jsearch": "JSearch", "adzuna": "Adzuna"}


def source_info() -> tuple[str, bool]:
    """(source name, snippets_only) of the active job source; JSearch defaults if it can't be built."""
    try:
        from scout.tools.sources import get_job_source

        src = get_job_source()
        return str(src.name), bool(src.snippets_only)
    except Exception:  # noqa: BLE001
        from scout.settings import get_settings

        name = get_settings().scout_job_source
        return name, name == "adzuna"


def demand_caveat(source_name: str) -> str:
    """The standing demand caveat (§4.6D), naming the active source."""
    label = SOURCE_LABELS.get(source_name, source_name)
    return (f"Postings show advertised demand, not the number of available candidates; "
            f"one aggregator ({label}) is used.")


def _norm(s: str | None) -> str:
    return " ".join((s or "").casefold().split())


def is_widened(state: dict[str, Any]) -> bool:
    """The searched area differs from the request (`widened_from` set, or a level-2 location change)."""
    plan: SearchPlan | None = state.get("search_plan")
    if plan is None:
        return False
    if plan.widened_from:
        return True
    return plan.broaden_level >= MAX_BROADEN and _norm(plan.location) != _norm(state.get("location"))


def clean_title(title: str) -> str:
    """Display form of a posting title: tags, "urgent", requisition codes and extra spaces removed."""
    t = _BRACKETS.sub(" ", title or "")
    t = _TITLE_NOISE.sub(" ", t)
    t = _REQ_CODE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip(" -–—|:,;/")
    return t or (title or "").strip()


def _title_groups(postings: list[Posting]) -> list[tuple[str, int]]:
    """(display title, count) per normalised title, sorted count desc → shorter key → alphabetical."""
    groups: dict[str, list[str]] = defaultdict(list)
    for p in postings:
        key = norm_title(p.title)
        if key:
            groups[key].append(clean_title(p.title))
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), len(kv[0]), kv[0]))
    out: list[tuple[str, int]] = []
    for _, names in ranked:
        display = sorted(Counter(names).items(), key=lambda kv: (-kv[1], kv[0].casefold(), kv[0]))[0][0]
        out.append((display, len(names)))
    return out


def suggested_title(relevant: list[Posting], role: str) -> tuple[str, int, str | None]:
    """(title, posting count, assumption) — the mode of cleaned titles in R (R13, §4.8 Recommendations)."""
    groups = _title_groups(relevant)
    if groups and groups[0][1] >= SUGGESTED_TITLE_MIN_COUNT:
        return groups[0][0], groups[0][1], None
    requested = clean_title(role) if role else "the requested role"
    why = ("no relevant postings" if not relevant
           else f"no posting title was used at least {SUGGESTED_TITLE_MIN_COUNT} times")
    count = next((c for t, c in groups if norm_title(t) == norm_title(requested)), 0)
    return requested, count, f"Suggested title is the requested role ({requested}) because {why}"


def alternative_titles(adjacent: list[Posting], exclude: str) -> list[AltTitle]:
    """Up to 3 titles from `adjacent` postings (count desc), never the suggested title."""
    out: list[AltTitle] = []
    for title, count in _title_groups(adjacent):
        if norm_title(title) == norm_title(exclude):
            continue
        out.append(AltTitle(title=title, posting_count=count))
        if len(out) >= MAX_ALT_TITLES:
            break
    return out


def _safe(name: str, fn: Callable[[], T], fallback: Callable[[], T], warnings: list[RunIssue]) -> T:
    """Run one metric; an exception → the fallback value + `METRIC_FAILED` (N11 failure row)."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        warnings.append(RunIssue(code="METRIC_FAILED",
                                 message=f"{name} could not be computed ({type(e).__name__}); "
                                         f"shown as not enough data"))
        return fallback()


def _fallback_outlook(n: int) -> OutlookResult:
    return OutlookResult(label="Hard to fill", row=0, confidence="Low",
                         confidence_reason="Low: the outlook could not be computed",
                         reason_template=f"Hard to fill: the outlook could not be computed; based on {n} "
                                         f"relevant postings.", n=n)


def _n_confidence(n: int, what: str) -> tuple[Confidence, str]:
    """Sample-size-only confidence (seniority mix has no row of its own in §4.7; uses the demand n cut-offs)."""
    level: Confidence = "High" if n >= CONF_HIGH_N else "Medium" if n >= CONF_MED_N else "Low"
    return level, f"{level}: {n} {what}"[:REASON_MAX_CHARS]


def _sentence(text: str) -> str:
    return text[:STATEMENT_MAX_CHARS]


# =============================================================================
# Skeletons, one per dimension
# =============================================================================
def build_skeletons(*, n: int, demand: DemandStats, recency: RecencyStats, employers: EmployerStats,
                    salary: SalaryStats, skills: SkillStats, seniority: SeniorityStats,
                    outlook: OutlookResult, caps: dict[str, Any], source_name: str, snippets_only: bool,
                    window: int, relevant_ids: list[str]) -> list[InsightSkeleton]:
    """The seven insight skeletons (ids `demand.volume` … `outlook`), confidence capped per §4.7."""

    def capped(conf: tuple[Confidence, str], **extra: Any) -> tuple[Confidence, str]:
        return apply_caps(conf[0], conf[1], **{**caps, **extra})

    e = employers.distinct_direct_employers
    out: list[InsightSkeleton] = []

    # ---- demand.volume -------------------------------------------------------------
    c, why = capped(demand_confidence(n, e, employers.top1_share))
    metrics = []
    if n:
        metrics = [Metric(name="Relevant postings", value=n, unit="postings"),
                   Metric(name="Unique postings retrieved", value=demand.unique, unit="postings"),
                   Metric(name="Direct employers", value=e, unit="employers")]
        if demand.source_total is not None:
            metrics.append(Metric(name="Source total (main query)", value=demand.source_total, unit="postings"))
    if n == 0:
        stmt = f"No relevant postings were found in the last {window} days."
    elif e == 0:
        stmt = (f"{n} relevant postings were found in the last {window} days, but no direct employers "
                f"were identified (all agency or undisclosed).")
    else:
        stmt = f"{n} relevant postings from {e} direct employers were found in the last {window} days."
    out.append(InsightSkeleton(id="demand.volume", dimension="demand", confidence=c, confidence_reason=why,
                               posting_count=n, metrics=metrics, evidence_posting_ids=relevant_ids[:MAX_EVIDENCE_IDS],
                               caveat=demand_caveat(source_name), template_statement=_sentence(stmt)))

    # ---- recency.age ------------------------------------------------------------------
    c, why = capped(recency_confidence(recency.n_dated, recency.n_unknown))
    metrics = []
    if not recency.insufficient and recency.median_age_days is not None:
        median = int(round(recency.median_age_days))
        metrics = [Metric(name="Median age", value=median, unit="days")]
        if recency.share_within_7d is not None:
            metrics.append(Metric(name="Posted in the last 7 days", value=recency.share_within_7d, unit="percent"))
        metrics.append(Metric(name="Dated postings", value=recency.n_dated, unit="postings"))
        if recency.stale_share is not None:
            metrics.append(Metric(name="Aged 31-60 days (of those up to 60 days old)", value=recency.stale_share,
                                  unit="percent"))
        stmt = (f"Half of the dated postings are {median} days old or less, and "
                f"{recency.share_within_7d:.1f}% were posted in the last 7 days.")
    else:
        stmt = f"Not enough dated postings to describe posting age ({recency.n_dated} dated postings)."
    caveat = f"Dates missing for {recency.n_unknown} postings" if recency.n_unknown else None
    out.append(InsightSkeleton(id="recency.age", dimension="recency", confidence=c, confidence_reason=why,
                               posting_count=recency.n_dated, metrics=metrics,
                               evidence_posting_ids=recency.evidence_ids[:MAX_EVIDENCE_IDS], caveat=caveat,
                               template_statement=_sentence(stmt)))

    # ---- employers.top ----------------------------------------------------------------
    c, why = capped(employers_confidence(n, e, employers.undisclosed_share))
    metrics = []
    if n:
        metrics = [Metric(name=ec.name[:80], value=ec.count, unit="postings")
                   for ec in employers.top_direct[:TOP_EMPLOYERS_N]]
        metrics += [Metric(name="Direct employers", value=e, unit="employers"),
                    Metric(name="Top employer share", value=employers.top1_share, unit="percent"),
                    Metric(name="Agency share", value=employers.agency_share, unit="percent"),
                    Metric(name="Undisclosed employer share", value=employers.undisclosed_share, unit="percent")]
    if employers.top_direct:
        top = employers.top_direct[0]
        stmt = f"{top.name} posts the most relevant ads ({top.count} postings) among {e} direct employers."
    elif n:
        stmt = "No direct employers were identified; all postings are from agencies or do not name the employer."
    else:
        stmt = "No employers can be ranked without relevant postings."
    out.append(InsightSkeleton(id="employers.top", dimension="employers", confidence=c, confidence_reason=why,
                               posting_count=n, metrics=metrics,
                               evidence_posting_ids=employers.evidence_ids[:MAX_EVIDENCE_IDS],
                               template_statement=_sentence(stmt)))

    # ---- pay.band ---------------------------------------------------------------------
    c, why = capped(compensation_confidence(salary), seniority_fallback=salary.seniority_fallback,
                    disclosure_pct=salary.disclosure_pct if n else None)
    metrics = []
    has_band = not salary.insufficient and None not in (salary.p25, salary.median, salary.p75)
    if has_band:
        metrics = [Metric(name="Median pay", value=salary.median, unit="currency_per_year"),
                   Metric(name="P25 pay", value=salary.p25, unit="currency_per_year"),
                   Metric(name="P75 pay", value=salary.p75, unit="currency_per_year"),
                   Metric(name="Usable salaries", value=salary.n_used, unit="postings")]
        stmt = (f"Advertised pay has a median of {format_money(salary.median, salary.currency)} a year, with "
                f"the middle 50% between {format_money(salary.p25, salary.currency)} and "
                f"{format_money(salary.p75, salary.currency)}.")
    else:
        stmt = (f"Not enough usable salaries for a pay band ({salary.n_used} usable of "
                f"{salary.n_disclosed} disclosed).")
    if n:
        metrics.append(Metric(name="Pay disclosed", value=salary.disclosure_pct, unit="percent"))
    caveat_parts = [x for x in (salary.seniority_note, salary.currency_note) if x]
    out.append(InsightSkeleton(id="pay.band", dimension="compensation", confidence=c, confidence_reason=why,
                               posting_count=salary.n_used, metrics=metrics,
                               evidence_posting_ids=salary.evidence_ids[:MAX_EVIDENCE_IDS],
                               caveat="; ".join(caveat_parts) or None, template_statement=_sentence(stmt)))

    # ---- skills.top -------------------------------------------------------------------
    c, why = capped(skills_confidence(skills.scope_n, skills.distinct_employers_in_scope, snippets_only),
                    seniority_fallback=skills.seniority_fallback)
    metrics = []
    if not skills.insufficient and skills.top:
        metrics = [Metric(name=s.name[:80], value=s.share, unit="percent") for s in skills.top[:TOP_SKILLS_N]]
        metrics.append(Metric(name="Postings with text", value=skills.scope_n, unit="postings"))
        stmt = f"The most requested skills are {', '.join(s.name for s in skills.top[:3])}."
    else:
        stmt = "Not enough posting text to rank skills."
    caveat = skills_caveat(snippets_only)
    if skills.seniority_fallback and seniority.requested:
        caveat += f"; {fallback_note('skills', seniority.n_at_requested)}"
    out.append(InsightSkeleton(id="skills.top", dimension="skills", confidence=c, confidence_reason=why,
                               posting_count=skills.scope_n, metrics=metrics,
                               evidence_posting_ids=skills.evidence_ids[:MAX_EVIDENCE_IDS], caveat=caveat,
                               template_statement=_sentence(stmt)))

    # ---- seniority.mix ----------------------------------------------------------------
    c, why = capped(_n_confidence(n, "relevant postings labelled by seniority"))
    dist = seniority.distribution
    metrics = [Metric(name=lv, value=dist.get(lv, 0), unit="postings") for lv in LEVELS] if n else []
    stated = [(lv, dist.get(lv, 0)) for lv in LEVELS if lv != "unspecified" and dist.get(lv, 0)]
    if stated:
        lv, k = sorted(stated, key=lambda x: (-x[1], LEVELS.index(x[0])))[0]
        stmt = (f"The most common stated level is {lv} ({k} postings); {dist.get('unspecified', 0)} "
                f"postings do not state a level.")
    elif n:
        stmt = "No relevant posting states a seniority level."
    else:
        stmt = "No seniority mix can be shown without relevant postings."
    caveat = None
    if seniority.requested and seniority.n_at_requested < SENIORITY_MIN_N and n:
        caveat = f"Only {seniority.n_at_requested} postings are at the requested {seniority.requested} level"
    out.append(InsightSkeleton(id="seniority.mix", dimension="seniority", confidence=c, confidence_reason=why,
                               posting_count=n, metrics=metrics, evidence_posting_ids=relevant_ids[:MAX_EVIDENCE_IDS],
                               caveat=caveat, template_statement=_sentence(stmt)))

    # ---- outlook ----------------------------------------------------------------------
    c, why = apply_caps(outlook.confidence, outlook.confidence_reason, **caps)
    metrics = [Metric(name="Relevant postings", value=outlook.n, unit="postings")]
    if outlook.stale is not None:
        metrics.append(Metric(name="Stale share (31-60 days)", value=outlook.stale, unit="percent"))
    if outlook.n:
        metrics += [Metric(name="Direct employers", value=outlook.direct_employers, unit="employers"),
                    Metric(name="Agency share", value=outlook.agency_share, unit="percent")]
    metrics.append(Metric(name="Rule fired", value=f"row {outlook.row}", unit="postings"))
    out.append(InsightSkeleton(id="outlook", dimension="outlook", confidence=c, confidence_reason=why,
                               posting_count=outlook.n, metrics=metrics,
                               evidence_posting_ids=relevant_ids[:MAX_EVIDENCE_IDS], caveat=OUTLOOK_CAVEAT,
                               template_statement=_sentence(outlook.reason_template)))
    return out


# =============================================================================
# Node
# =============================================================================
def aggregate(state: dict[str, Any]) -> dict:
    """N11: analytics over R, insight skeletons, suggested/alternative titles (§4.6, §4.7)."""
    emit("aggregate", message="Computing the market numbers")
    unique: dict[str, Posting] = state.get("unique_postings") or {}
    results: dict[str, PostingLabel] = state.get("batch_results") or {}
    labels = {i: results[i] for i in unique if i in results}
    relevant = [unique[i] for i in unique if i in labels and labels[i].relevance == "relevant"]
    adjacent = [unique[i] for i in unique if i in labels and labels[i].relevance == "adjacent"]
    n = len(relevant)
    country = (state.get("country") or "").lower()
    seniority = state.get("seniority")
    run_ts: datetime = state.get("run_timestamp") or datetime.now(timezone.utc)
    plan: SearchPlan | None = state.get("search_plan")
    window = plan.date_range if plan else FIRST_PASS_WINDOW_DAYS
    source_name, snippets_only = source_info()
    warnings: list[RunIssue] = []

    demand = _safe("Demand", lambda: compute_demand(
        retrieved=int(state.get("retrieved_postings") or len(state.get("raw_postings") or [])),
        unique=len(unique), duplicates_removed=int(state.get("duplicates_removed") or 0),
        missing_id_removed=int(state.get("missing_id_removed") or 0),
        multi_location_merged=int(state.get("multi_location_merged") or 0),
        screened=len(labels), relevant=n, market_totals=list(state.get("market_totals") or []),
        search_plan=plan, source_name=SOURCE_LABELS.get(source_name, source_name)),
        lambda: DemandStats(unique=len(unique), screened=len(labels), relevant=n), warnings)
    recency = _safe("Recency", lambda: compute_recency(relevant, run_ts), RecencyStats, warnings)
    employers = _safe("Top employers", lambda: compute_employers(relevant, labels), EmployerStats, warnings)
    salary = _safe("Pay", lambda: compute_salary(relevant, labels, country, seniority,
                                                 state.get("requested_currency")),
                   lambda: SalaryStats(currency=COUNTRY_CURRENCY.get(country, ""), n_relevant=n), warnings)
    skills = _safe("Skills", lambda: compute_skills(relevant, labels, seniority), SkillStats, warnings)
    sen = _safe("Seniority", lambda: compute_seniority(relevant, labels, seniority),
                lambda: SeniorityStats(requested=seniority), warnings)
    broaden = int(state.get("broaden_attempts") or 0)
    widened = is_widened(state)
    fetch_stopped = bool(state.get("fatal_fetch_error")) and broaden < MAX_BROADEN
    outlook = _safe("Outlook", lambda: compute_outlook(n=n, recency=recency, employers=employers,
                                                      broaden_attempts=broaden, fetch_stopped=fetch_stopped,
                                                      widened=widened),
                    lambda: _fallback_outlook(n), warnings)

    failed_ids = {pid for be in (state.get("batch_errors") or []) for pid in be.posting_ids if pid not in labels}
    screened = len(labels)
    attempted = screened + len(failed_ids)
    skipped_share = (100.0 * len(failed_ids) / attempted) if attempted else 0.0
    caps = {"n_relevant": n, "confidence_cap": state.get("confidence_cap") or "High",
            "skipped_batch_share": skipped_share}

    title, title_count, title_note = suggested_title(relevant, state.get("role") or "")
    skeletons = build_skeletons(n=n, demand=demand, recency=recency, employers=employers, salary=salary,
                                skills=skills, seniority=sen, outlook=outlook, caps=caps,
                                source_name=source_name, snippets_only=snippets_only, window=window,
                                relevant_ids=[p.id for p in relevant])
    analytics = MarketAnalytics(
        demand=demand, recency=recency, employers=employers, salary=salary, skills=skills, seniority=sen,
        outlook=outlook, insight_skeletons=skeletons, suggested_title=title, suggested_title_count=title_count,
        alternative_titles=alternative_titles(adjacent, title), snippets_only=snippets_only)

    assumptions = list(salary.assumptions)
    for note in (salary.seniority_note,
                 fallback_note("skills", sen.n_at_requested) if skills.seniority_fallback and seniority else None,
                 title_note):
        if note:
            assumptions.append(note)
    if n == 0:
        warnings.append(RunIssue(code="NO_RELEVANT_POSTINGS",
                                 message=f"No relevant postings found in the last {window} days"))
    elif employers.distinct_direct_employers == 0 and not employers.top_direct:
        warnings.append(RunIssue(code="NO_DIRECT_EMPLOYERS",
                                 message="No direct employers identified (all agency or undisclosed)"))
    out: dict[str, Any] = {"analytics": analytics, "postings_analysed": n}
    if assumptions:
        out["assumptions_made"] = assumptions
    if warnings:
        out["warnings"] = warnings
    return out
