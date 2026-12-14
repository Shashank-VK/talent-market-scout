"""Typed number audit of the LLM-written brief fields (PRD §4.8F, ISS-07, B12).

Every numeric token in the summary, statements, outlook reason and rationale must match an
analytics value of the same unit class (percent / currency / days / count) within
`max(1, AUDIT_TOLERANCE * value)`. Published constants pass only in their own class.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from scout.constants import AUDIT_TOLERANCE, MAX_ALT_TITLES, PUBLISHED_CONSTANTS
from scout.schemas import MarketAnalytics, Recommendations

UnitClass = Literal["percent", "currency", "days", "count", "bare"]

_CORE = re.compile(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)")
_CODES = ("USD", "INR", "GBP", "EUR", "AUD", "CAD", "SGD", "NZD", "ZAR", "BRL", "MXN", "PLN", "CHF")
_PREFIX = re.compile(r"(?:[$£€₹¥]|\b(?:rs\.?|" + "|".join(c.lower() for c in _CODES) + r"))\s?$", re.I)
_SUFFIX = re.compile(
    r"(?:(?P<word>\s?(?:lakhs?|lacs?|lpa|crores?|million|mn|billion|bn)\b)"
    r"|(?P<letter>(?:k|K|M)(?![A-Za-z])|\s?(?:L|Cr|cr)(?![A-Za-z])))")
_MULT: dict[str, float] = {"k": 1e3, "l": 1e5, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5,
                           "lpa": 1e5, "cr": 1e7, "crore": 1e7, "crores": 1e7, "m": 1e6,
                           "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9}
_PERCENT = re.compile(r"\s?(?:%|percent\b|per cent\b|pct\b)", re.I)
_WORDS = re.compile(r"[ \t]*-?[ \t]*([A-Za-z]+)(?:[ \t]+([A-Za-z]+))?")
_RANGE = re.compile(r"\s*(?:-|–|—|to)\s*[$£€₹¥]?\d")
_COUNT_WORDS = {"posting", "postings", "employer", "employers", "role", "roles", "company",
                "companies", "job", "jobs", "ad", "ads", "listing", "listings", "opening",
                "openings", "vacancies", "salaries"}
_DAY_WORDS = {"day", "days"}
_LABELS: dict[str, str] = {"percent": "percents", "currency": "currency values", "count": "counts",
                           "days": "days", "bare": "values"}


@dataclass(frozen=True)
class NumToken:
    raw: str
    value: float
    unit: UnitClass
    start: int


def extract_numbers(text: str) -> list[NumToken]:
    """Numeric tokens with a normalised value (k, L/lakh, Cr, M) and a unit class (§4.8F)."""
    tokens: list[NumToken] = []
    ranged: list[bool] = []
    for m in _CORE.finditer(text):
        start, end = m.start(), m.end()
        value = float(m.group(1).replace(",", ""))
        unit: UnitClass = "bare"
        if re.search(r"middle\s*$", text[max(0, start - 10):start], re.I) and \
                _PERCENT.match(text, end):
            continue                                  # "middle 50%" is the band label
        raw_start = start
        pre = _PREFIX.search(text[max(0, start - 5):start])
        if pre:
            unit = "currency"
            raw_start = max(0, start - 5) + pre.start()
        sm = _SUFFIX.match(text, end)
        if sm:
            key = sm.group(0).strip().casefold()
            value *= _MULT[key]
            unit, end = "currency", sm.end()
        pm = _PERCENT.match(text, end)
        if pm and unit == "bare":
            unit, end = "percent", pm.end()
        if unit == "bare":
            wm = _WORDS.match(text, end)
            if wm:
                w1 = wm.group(1)
                w2 = (wm.group(2) or "").casefold()
                if w1.upper() in _CODES:
                    unit = "currency"
                elif w1.casefold() in _DAY_WORDS or w2 in _DAY_WORDS:
                    unit = "days"
                elif w1.casefold() in _COUNT_WORDS or w2 in _COUNT_WORDS:
                    unit = "count"
        tokens.append(NumToken(raw=text[raw_start:end].strip(), value=value, unit=unit, start=m.start()))
        ranged.append(bool(_RANGE.match(text, end)))
    # "31-60 days", "30-40%": the left end of a range takes the right end's class
    for i in range(len(tokens) - 2, -1, -1):
        if ranged[i] and tokens[i].unit == "bare" and tokens[i + 1].unit != "bare":
            t = tokens[i]
            tokens[i] = NumToken(raw=t.raw, value=t.value, unit=tokens[i + 1].unit, start=t.start)
    return tokens


def _num(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def allowed_values(analytics: MarketAnalytics, run_year: int | None = None) -> dict[str, set[float]]:
    """Every number in the analytics model by unit class, plus the published constants."""
    out: dict[str, set[float]] = {k: set() for k in ("percent", "currency", "days", "count")}

    def add(cls: str, *vals: object) -> None:
        for v in vals:
            f = _num(v)
            if f is not None:
                out[cls].add(f)

    d, r, e, s, k, sen, o = (analytics.demand, analytics.recency, analytics.employers, analytics.salary,
                             analytics.skills, analytics.seniority, analytics.outlook)
    add("count", d.retrieved, d.unique, d.duplicates_removed, d.missing_id_removed,
        d.multi_location_merged, d.screened, d.relevant, d.source_total)
    add("count", *r.buckets.values(), r.n_dated, r.n_unknown, r.stale_n_window)
    add("percent", *r.bucket_pct.values(), r.share_within_7d, r.stale_share)
    add("days", r.median_age_days)
    add("count", e.distinct_direct_employers, *(x.count for x in e.top_direct))
    add("percent", e.top1_share, e.agency_share, e.undisclosed_share, *(x.share for x in e.top_direct))
    add("count", s.n_relevant, s.n_disclosed, s.n_used, s.distinct_employers_used,
        s.period_conflicts, *s.exclusions.values())
    add("percent", s.disclosure_pct, s.max_employer_share_used)
    add("currency", s.median, s.p25, s.p75, s.iqr, s.min, s.max)
    add("count", k.scope_n, k.distinct_employers_in_scope, *(x.count for x in k.top))
    add("percent", *(x.share for x in k.top))
    add("count", *sen.distribution.values(), sen.n_at_requested)
    add("count", o.n, o.direct_employers)
    add("percent", o.stale, o.agency_share)
    add("count", analytics.suggested_title_count, *(a.posting_count for a in analytics.alternative_titles))
    unit_class = {"postings": "count", "employers": "count", "percent": "percent", "days": "days",
                  "currency_per_year": "currency"}
    for sk in analytics.insight_skeletons:
        add("count", sk.posting_count)
        for mt in sk.metrics:
            add(unit_class[mt.unit], mt.value)
    out["bare"] = set().union(*out.values())          # analytics values only
    year = run_year or datetime.now(timezone.utc).year
    out["bare"] |= {float(x) for x in (*range(1, 11), year)}
    for cls, vals in PUBLISHED_CONSTANTS.items():      # constants pass only in their own class
        add(cls, *vals)
    add("count", *range(1, 11), year)
    return out


def _matches(value: float, allowed: set[float]) -> bool:
    return any(abs(value - a) <= max(1.0, AUDIT_TOLERANCE * abs(a)) for a in allowed)


def audit_texts(texts: dict[str, str], analytics: MarketAnalytics,
                run_year: int | None = None) -> list[str]:
    """Issues such as "summary: 60% not found in analytics percents"; empty list = clean."""
    allowed = allowed_values(analytics, run_year)
    issues: list[str] = []
    for field, text in texts.items():
        for tok in extract_numbers(text or ""):
            if not _matches(tok.value, allowed[tok.unit]):
                issues.append(f"{field}: {tok.raw} not found in analytics {_LABELS[tok.unit]}")
    return issues


def check_recommendations(recs: Recommendations, analytics: MarketAnalytics) -> list[str]:
    """Recommendations must equal analytics: title (casefold), salary band, top skills, alt titles."""
    issues: list[str] = []
    if recs.suggested_job_title.strip().casefold() != analytics.suggested_title.strip().casefold():
        issues.append(f"recommendations: title {recs.suggested_job_title!r} != {analytics.suggested_title!r}")
    s = analytics.salary
    band = recs.recommended_salary_band
    has_band = not s.insufficient and None not in (s.p25, s.median, s.p75)
    if has_band and band is None:
        issues.append("recommendations: salary band missing although analytics has one")
    elif not has_band and band is not None:
        issues.append("recommendations: salary band given although analytics has none")
    elif band is not None and (band.currency != s.currency or band.p25 != s.p25 or band.median != s.median
                               or band.p75 != s.p75 or band.n_used != s.n_used):
        issues.append("recommendations: salary band differs from analytics")
    if list(recs.top_skills_for_jd) != list(analytics.skills.top_skills_for_jd):
        issues.append("recommendations: top skills differ from analytics")
    want = [(a.title.casefold(), a.posting_count) for a in analytics.alternative_titles]
    got = [(a.title.casefold(), a.posting_count) for a in recs.alternative_titles]
    if got != want[:MAX_ALT_TITLES]:
        issues.append("recommendations: alternative titles differ from analytics")
    return issues
