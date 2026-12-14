"""Insight confidence tags and caps (PRD §4.7, A-17, ADR-05 rev 4.2).

Every function returns `(level, reason)`; the reason starts "<Level>: " and is <= 160 chars,
e.g. "Medium: 42 disclosed salaries from 9 employers".
"""

from __future__ import annotations

from scout.constants import (
    CONF_HIGH_EMPLOYERS,
    CONF_HIGH_N,
    CONF_MED_EMPLOYERS,
    CONF_MED_N,
    CONF_TOP1_SHARE_MAX,
    CONF_UNDISCLOSED_MAX,
    CONF_UNKNOWN_DATE_MAX,
    PAY_DISCLOSURE_MIN,
    PAY_HIGH_EMPLOYERS,
    PAY_HIGH_N,
    PAY_MAX_EMPLOYER_SHARE,
    PAY_MED_EMPLOYERS,
    PAY_MED_N,
    REASON_MAX_CHARS,
    SALARY_MIN_N,
    SKIPPED_BATCH_SHARE_CAP,
    SNIPPET_MAX_CHARS,
    THIN_DATA_N,
)
from scout.schemas import Confidence, SalaryStats

_RANK: dict[str, int] = {"Low": 0, "Medium": 1, "High": 2}

SKILLS_CAVEAT_FULL = (f"Skill counts come from the first {SNIPPET_MAX_CHARS:,} characters of each "
                      "description, so they are lower bounds")
SKILLS_CAVEAT_SNIPPETS = "Skill counts are lower bounds (snippets only)"


def lower(a: Confidence, b: Confidence) -> Confidence:
    """The lower of two levels."""
    return a if _RANK[a] <= _RANK[b] else b


def _r(level: Confidence, detail: str) -> tuple[Confidence, str]:
    return level, f"{level}: {detail}"[:REASON_MAX_CHARS]


def _pct(x: float) -> str:
    return f"{x:.1f}%"


def demand_confidence(n: int, direct_employers: int, top1_share: float) -> tuple[Confidence, str]:
    """§4.7 demand volume row; no direct employers -> Low (R12)."""
    base = f"{n} relevant postings from {direct_employers} direct employers"
    if direct_employers == 0:
        return _r("Low", f"{n} relevant postings, no direct employers identified")
    if n >= CONF_HIGH_N and direct_employers >= CONF_HIGH_EMPLOYERS and top1_share <= CONF_TOP1_SHARE_MAX:
        return _r("High", f"{base}, top employer {_pct(top1_share)}")
    if n >= CONF_MED_N and direct_employers >= CONF_MED_EMPLOYERS:
        return _r("Medium", base)
    return _r("Low", base)


def recency_confidence(n_dated: int, n_unknown: int) -> tuple[Confidence, str]:
    """§4.7 recency row: unknown share is a percent of all postings with or without a date."""
    total = n_dated + n_unknown
    unknown_pct = 100 * n_unknown / total if total else 0.0
    base = f"{n_dated} dated postings, {_pct(unknown_pct)} undated"
    if n_dated >= CONF_HIGH_N and unknown_pct <= CONF_UNKNOWN_DATE_MAX:
        return _r("High", base)
    if n_dated >= CONF_MED_N:
        return _r("Medium", base)
    return _r("Low", base)


def employers_confidence(n: int, direct_employers: int, undisclosed_share: float) -> tuple[Confidence, str]:
    """§4.7 top-employers row."""
    if direct_employers == 0:
        return _r("Low", f"{n} relevant postings, no direct employers identified")
    base = f"{n} relevant postings from {direct_employers} direct employers"
    if (n >= CONF_HIGH_N and direct_employers >= CONF_HIGH_EMPLOYERS
            and undisclosed_share <= CONF_UNDISCLOSED_MAX):
        return _r("High", f"{base}, {_pct(undisclosed_share)} undisclosed")
    if n >= CONF_MED_N and direct_employers >= CONF_MED_EMPLOYERS:
        return _r("Medium", base)
    return _r("Low", base)


def compensation_confidence(salary: SalaryStats) -> tuple[Confidence, str]:
    """§4.7 compensation row (n_used, employers, dominance, disclosure)."""
    n, e = salary.n_used, salary.distinct_employers_used
    if n < SALARY_MIN_N:
        return _r("Low", f"not enough data ({n} usable salaries)")
    base = f"{n} disclosed salaries from {e} employers"
    if (n >= PAY_HIGH_N and e >= PAY_HIGH_EMPLOYERS
            and salary.max_employer_share_used <= PAY_MAX_EMPLOYER_SHARE
            and salary.disclosure_pct >= PAY_DISCLOSURE_MIN):
        return _r("High", base)
    if n >= PAY_MED_N and e >= PAY_MED_EMPLOYERS:
        return _r("Medium", base)
    return _r("Low", base)


def skills_confidence(scope_n: int, distinct_employers: int, snippets_only: bool) -> tuple[Confidence, str]:
    """§4.7 skills row; never High only when the source is snippet-only (ADR-05 rev 4.2)."""
    base = f"{scope_n} postings with text from {distinct_employers} employers"
    if (not snippets_only and scope_n >= CONF_HIGH_N
            and distinct_employers >= CONF_HIGH_EMPLOYERS):
        return _r("High", base)
    if scope_n >= CONF_MED_N and distinct_employers >= CONF_MED_EMPLOYERS:
        suffix = "; snippets only, so never High" if snippets_only and scope_n >= CONF_HIGH_N else ""
        return _r("Medium", base + suffix)
    return _r("Low", base)


def skills_caveat(snippets_only: bool) -> str:
    """Standing caveat on the skills insight (R10)."""
    return SKILLS_CAVEAT_SNIPPETS if snippets_only else SKILLS_CAVEAT_FULL


def apply_caps(level: Confidence, reason: str, *, n_relevant: int,
               confidence_cap: Confidence = "High", seniority_fallback: bool = False,
               skipped_batch_share: float = 0.0,
               disclosure_pct: float | None = None) -> tuple[Confidence, str]:
    """§4.7 caps, applied after the table; each lowers, never raises."""
    causes: list[tuple[Confidence, str]] = []
    if n_relevant < THIN_DATA_N:
        causes.append(("Low", f"thin data (n={n_relevant})"))
    if confidence_cap != "High":
        causes.append((confidence_cap, "vague answer or widened area"))
    if seniority_fallback:
        causes.append(("Medium", "seniority fallback"))
    if skipped_batch_share > SKIPPED_BATCH_SHARE_CAP:
        causes.append(("Medium", f"skipped batches cover {_pct(skipped_batch_share)}"))
    if disclosure_pct is not None and disclosure_pct < PAY_DISCLOSURE_MIN:
        causes.append(("Medium", f"pay disclosed in {_pct(disclosure_pct)}"))

    new = level
    for cap, _ in causes:
        new = lower(new, cap)
    applied = [why for cap, why in causes if _RANK[cap] < _RANK[level]]
    if new == level:
        return level, reason[:REASON_MAX_CHARS]
    detail = reason.split(": ", 1)[1] if reason.startswith(f"{level}: ") else reason
    return new, f"{new}: {detail}; capped ({', '.join(applied)})"[:REASON_MAX_CHARS]
