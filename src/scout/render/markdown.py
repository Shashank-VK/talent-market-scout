"""Markdown renderer: a pure function of one `MarketBrief` (PRD §4.8F, UT-REN-01…02).

Order: title + scope (⚠️ widened line) → ⚠️ caveat block → outlook banner → summary → key numbers
→ insights (statement + metrics line "(Medium confidence · 42 postings)") → recommendations →
evidence links (5) → run notes → source credit.

Precision (§4.8F): counts integers, percentages 1 decimal, days integers, salaries displayed rounded
to the nearest 1,000 (INR with Indian grouping and lakh, e.g. "₹12,50,000 (12.5 L)").
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scout.constants import COUNTRY_CURRENCY, COUNTRY_NAMES, THIN_DATA_N
from scout.schemas import Insight, MarketBrief, Metric

EVIDENCE_LINKS_N = 5

CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$", "CAD": "C$", "AUD": "A$", "NZD": "NZ$", "SGD": "S$", "GBP": "£", "EUR": "€",
    "INR": "₹", "CHF": "CHF ", "PLN": "zł ", "ZAR": "R ", "BRL": "R$", "MXN": "MX$",
}
DIMENSION_TITLES: dict[str, str] = {
    "demand": "Demand", "recency": "Posting age", "employers": "Top hiring employers",
    "compensation": "Pay", "skills": "Skills", "seniority": "Seniority mix", "outlook": "Hiring outlook",
}
# Warning codes that put a line in the ⚠️ caveat block (§4.8F "Caveats").
CAVEAT_CODES: dict[str, str] = {
    "THIN_DATA_RETRIES_EXHAUSTED": "Retries exhausted",
    "FETCH_STOPPED": "Fetching stopped early",
    "RATE_LIMITED": "Fetching stopped early",
    "QUOTA_EXHAUSTED": "Fetching stopped early",
    "NARRATIVE_TEMPLATE_USED": "Narrative written from a template",
}


# =============================================================================
# Number formatting (shared with aggregate / write_brief)
# =============================================================================
def group_western(n: int) -> str:
    return f"{n:,}"


def group_indian(n: int) -> str:
    """12,50,000 style: last three digits, then pairs."""
    sign, s = ("-", str(-n)) if n < 0 else ("", str(n))
    if len(s) <= 3:
        return sign + s
    head, tail = s[:-3], s[-3:]
    pairs: list[str] = []
    while len(head) > 2:
        pairs.insert(0, head[-2:])
        head = head[:-2]
    if head:
        pairs.insert(0, head)
    return sign + ",".join(pairs + [tail])


def round_thousand(v: float) -> int:
    """Nearest 1,000, halves up (display only; JSON keeps the whole value)."""
    return int((float(v) + 500) // 1000 * 1000) if v >= 0 else -round_thousand(-v)


def format_money(value: float, currency: str | None) -> str:
    """"₹12,50,000 (12.5 L)" for INR; "$95,000 USD" otherwise. Rounded to the nearest 1,000."""
    r = round_thousand(value)
    code = (currency or "").upper()
    if code == "INR":
        lakh = f"{r / 1e5:.1f}".removesuffix(".0")
        return f"₹{group_indian(r)} ({lakh} L)"
    sym = CURRENCY_SYMBOLS.get(code, "")
    return f"{sym}{group_western(r)} {code}".strip()


def format_count(v: float | int) -> str:
    return group_western(int(round(float(v))))


def format_percent(v: float | int) -> str:
    return f"{float(v):.1f}%"


def format_metric_value(m: Metric, currency: str | None) -> str:
    """One metric value per its unit (§4.8F precision)."""
    if isinstance(m.value, str):
        return m.value
    if m.unit == "percent":
        return format_percent(m.value)
    if m.unit == "days":
        d = int(round(float(m.value)))
        return f"{d} day" if d == 1 else f"{d} days"
    if m.unit == "currency_per_year":
        return f"{format_money(float(m.value), currency)} a year"
    return format_count(m.value)


def not_enough(n: int) -> str:
    return f"Not enough data (n = {n})"


# =============================================================================
# Sections
# =============================================================================
def _currency(brief: MarketBrief) -> str | None:
    band = brief.recommendations.recommended_salary_band
    if band is not None:
        return band.currency
    return COUNTRY_CURRENCY.get((brief.request.country or "").lower())


def _place(brief: MarketBrief) -> str:
    req = brief.request
    country = COUNTRY_NAMES.get((req.country or "").lower(), (req.country or "").upper())
    parts = [p for p in (req.location, country) if p]
    return ", ".join(dict.fromkeys(parts)) or "unspecified location"


def _header(brief: MarketBrief) -> list[str]:
    role = brief.request.role or brief.recommendations.suggested_job_title
    scope = brief.search_scope
    searched = scope.searched_location or _place(brief)
    lines = [f"# Talent market brief: {role}, {_place(brief)}", "",
             f"Searched: {searched} · last {scope.date_window_days} days · "
             f"generated {brief.generated_at.strftime('%Y-%m-%d %H:%M')} UTC"]
    if scope.widened:
        lines += ["", f"⚠️ Searched: {searched} (widened from {scope.requested_location or 'the requested area'})"]
    return lines


def _caveats(brief: MarketBrief) -> list[str]:
    notes = brief.run_notes
    out: list[str] = []
    n = notes.postings_analysed
    if n < THIN_DATA_N:
        out.append(f"Thin data: only {n} relevant postings were analysed; every figure is directional.")
    seen: set[str] = set()
    for w in notes.warnings:
        if w.code in CAVEAT_CODES and w.message not in seen:
            seen.add(w.message)
            label = CAVEAT_CODES[w.code]
            out.append(w.message if w.message.casefold().startswith(label.casefold()) else f"{label}: {w.message}")
    if notes.batch_errors:
        out.append(f"Skipped batches: {notes.batch_errors} screening batch(es) failed; their postings "
                   f"were not analysed.")
    if brief.search_scope.widened:
        out.append(f"Search area widened to {brief.search_scope.searched_location or 'the whole country'}.")
    if not out:
        return []
    return ["", *[f"> ⚠️ {line}" for line in out]]


def _metrics_line(metrics: list[Metric], currency: str | None) -> str:
    return " · ".join(f"{m.name}: {format_metric_value(m, currency)}" for m in metrics)


def _outlook(brief: MarketBrief) -> list[str]:
    o = brief.hiring_outlook
    lines = ["", f"## Hiring outlook: **{o.label}**", "", o.reason]
    ins = next((i for i in brief.insights if i.id == "outlook"), None)
    if ins is not None:
        if ins.metrics:
            lines += ["", f"Inputs: {_metrics_line(ins.metrics, _currency(brief))}"]
        lines += ["", f"*({ins.confidence} confidence · {ins.posting_count} postings)*"]
    return lines


def _key_numbers(brief: MarketBrief) -> list[str]:
    cur = _currency(brief)
    lines = ["", "## Key numbers", ""]
    for m in brief.key_numbers:
        lines.append(f"- {m.name}: {format_metric_value(m, cur)}")
    if not any(m.unit == "currency_per_year" for m in brief.key_numbers):
        pay = next((i for i in brief.insights if i.dimension == "compensation"), None)
        lines.append(f"- Median pay: {not_enough(pay.posting_count if pay else 0)}")
    return lines


def _has_figures(ins: Insight) -> bool:
    if not ins.metrics:
        return False
    if ins.dimension == "compensation":
        return any(m.unit == "currency_per_year" for m in ins.metrics)
    return True


def _insights(brief: MarketBrief) -> list[str]:
    cur = _currency(brief)
    lines = ["", "## Insights"]
    for ins in brief.insights:
        if ins.id == "outlook":
            continue
        lines += ["", f"### {DIMENSION_TITLES.get(ins.dimension, ins.dimension.title())}", "", ins.statement, "",
                  f"*({ins.confidence} confidence · {ins.posting_count} postings)* {ins.confidence_reason}"]
        figures = _metrics_line(ins.metrics, cur) if ins.metrics else ""
        if not _has_figures(ins):
            figures = not_enough(ins.posting_count) + (f" · {figures}" if figures else "")
        lines += ["", f"- {figures}"]
        if ins.caveat:
            lines += ["", f"> {ins.caveat}"]
    return lines


def _recommendations(brief: MarketBrief) -> list[str]:
    r = brief.recommendations
    lines = ["", "## Recommendations", "",
             f"- **Suggested job title:** {r.suggested_job_title} "
             f"(used in {r.suggested_job_title_posting_count} postings)"]
    band = r.recommended_salary_band
    if band is not None:
        lines.append(f"- **Salary band ({band.currency} a year, n = {band.n_used}):** "
                     f"P25 {format_money(band.p25, band.currency)} · P50 {format_money(band.median, band.currency)}"
                     f" · P75 {format_money(band.p75, band.currency)}")
        lines.append(f"  - {band.label}")
    else:
        lines.append(f"- **Salary band:** {r.salary_band_note or 'not available'}")
    skills = ", ".join(r.top_skills_for_jd) if r.top_skills_for_jd else "none common enough to recommend"
    lines.append(f"- **Top skills for the JD:** {skills}")
    if r.alternative_titles:
        alts = "; ".join(f"{a.title} ({a.posting_count} postings)" for a in r.alternative_titles)
        lines.append(f"- **Alternative titles:** {alts}")
    lines += ["", r.rationale]
    return lines


def _evidence_ids(brief: MarketBrief) -> list[str]:
    """Up to 5 distinct evidence ids, taking one from each insight in turn (round robin)."""
    pools = [list(i.evidence_posting_ids) for i in brief.insights if i.evidence_posting_ids]
    out: list[str] = []
    while pools and len(out) < EVIDENCE_LINKS_N:
        for pool in list(pools):
            while pool and pool[0] in out:
                pool.pop(0)
            if pool:
                out.append(pool.pop(0))
                if len(out) >= EVIDENCE_LINKS_N:
                    break
            if not pool:
                pools.remove(pool)
    return out


def _get(p: Any, key: str) -> Any:
    return p.get(key) if isinstance(p, Mapping) else getattr(p, key, None)


def _evidence(brief: MarketBrief, evidence: Mapping[str, Any] | None) -> list[str]:
    ids = _evidence_ids(brief)
    lines = ["", "## Evidence", ""]
    if not ids:
        return lines + ["No postings to link."]
    for pid in ids:
        p = (evidence or {}).get(pid)
        if p is None:
            lines.append(f"- Posting `{pid}`")
            continue
        label = " · ".join(x for x in (_get(p, "title"), _get(p, "company")) if x) or pid
        label = label.replace("[", "(").replace("]", ")")
        url = _get(p, "url") or ""
        lines.append(f"- [{label}]({url})" if url else f"- {label}")
    return lines


def _run_notes(brief: MarketBrief) -> list[str]:
    n = brief.run_notes
    f = n.funnel
    lines = ["", "## Run notes", "",
             f"- Thread id: `{n.thread_id}`",
             f"- Postings analysed: {n.postings_analysed} relevant of {f.screened} screened "
             f"({f.retrieved} retrieved, {f.unique} unique, {f.duplicates_removed} duplicates removed, "
             f"{f.multi_location_merged} multi-location merged, {f.missing_id_removed} without an id)"]
    if f.source_total_scope:
        lines.append(f"- Market total: {f.source_total_scope}")
    else:
        lines.append("- Market total: unavailable from this source")
    lines.append(f"- Source calls: {n.api_calls} (HTTP requests: {n.http_requests}); "
                 f"broadened searches: {n.broaden_attempts}; window: {n.date_window_days} days")
    if n.questions_and_answers:
        lines.append("- Questions and answers:")
        for qa in n.questions_and_answers:
            ans = qa.answer if qa.answered else f"(default) {qa.default_applied or 'none'}"
            lines.append(f"  - Q: {qa.question} A: {ans}")
    else:
        lines.append("- Questions and answers: no clarifying questions were needed")
    if n.assumptions_made:
        lines.append("- Assumptions:")
        lines += [f"  - {a}" for a in n.assumptions_made]
    if n.search_plans_used:
        lines.append("- Search plans used:")
        for p in n.search_plans_used:
            titles = ", ".join(p.title_variants)
            where = p.location or COUNTRY_NAMES.get(p.country, p.country.upper())
            lines.append(f"  - level {p.broaden_level}: {titles} in {where}, last {p.date_range} days")
    excl = {k: v for k, v in n.salary_exclusions.items() if v}
    if excl:
        lines.append("- Salary exclusions: " + ", ".join(f"{k} {v}" for k, v in excl.items()))
    if n.currency_note:
        lines.append(f"- Currency: {n.currency_note}")
    if n.budget_note:
        lines.append(f"- Budget mentioned: {n.budget_note}")
    for label, issues in (("Warnings", n.warnings), ("Errors", n.errors)):
        if issues:
            lines.append(f"- {label}:")
            lines += [f"  - {i.code}: {i.message}" for i in issues]
    if n.models_used:
        lines.append(f"- Models: {', '.join(n.models_used)}")
    return lines


def render_markdown(brief: MarketBrief, evidence: Mapping[str, Any] | None = None) -> str:
    """The brief as Markdown (§4.8F). `evidence` (posting id → Posting/dict) supplies the link texts."""
    lines: list[str] = []
    lines += _header(brief)
    lines += _caveats(brief)
    lines += _outlook(brief)
    lines += ["", "## Summary", "", brief.summary]
    lines += _key_numbers(brief)
    lines += _insights(brief)
    lines += _recommendations(brief)
    lines += _evidence(brief, evidence)
    lines += _run_notes(brief)
    ds = brief.data_source
    lines += ["", "---", "", f"{ds.attribution_text} ({ds.url})", ""]
    return "\n".join(lines)
