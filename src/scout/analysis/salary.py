"""Salary normalisation and statistics (PRD §4.6B, revision 4; JSearch probe research/26).

JSearch leaves the structured salary fields empty, so pay is first parsed from `Posting.pay_text`
by `parse_pay_text` (deterministic regex). Everything is annualised in the country's local
currency before statistics run; nothing is ever converted (S3).
"""

from __future__ import annotations

import math
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any

from scout.analysis.dedupe import is_undisclosed, norm_company
from scout.analysis.seniority import fallback_note, scope_by_seniority
from scout.config import salary_rules
from scout.constants import (
    COUNTRY_CURRENCY,
    DAYS_PER_YEAR,
    HOURS_PER_YEAR,
    MAX_EVIDENCE_IDS,
    MONTHS_PER_YEAR,
    OUTLIER_IQR_K,
    OUTLIER_MIN_N,
    SALARY_MIN_N,
    SENIORITY_MIN_N_PAY,
    WEEKS_PER_YEAR,
)
from scout.schemas import Posting, PostingLabel, SalaryStats

EXCLUSION_REASONS: tuple[str, ...] = (
    "PREDICTED", "MISSING", "INVALID", "AMBIGUOUS_PERIOD", "FOREIGN_CURRENCY", "OUT_OF_BOUNDS", "OUTLIER",
)
PERIOD_MULT: dict[str, int] = {
    "hour": HOURS_PER_YEAR, "day": DAYS_PER_YEAR, "week": WEEKS_PER_YEAR, "month": MONTHS_PER_YEAR, "year": 1,
}
_ASSUMPTION_TEXT: dict[str, str] = {
    "hour": f"hourly pay annualised at {HOURS_PER_YEAR:,} h",
    "day": f"daily pay annualised at {DAYS_PER_YEAR} days",
    "week": f"weekly pay annualised at {WEEKS_PER_YEAR} weeks",
    "month": f"monthly pay annualised at {MONTHS_PER_YEAR} months",
}
_DEFAULT_DOLLAR_LOCAL = ("USD", "CAD", "AUD", "NZD", "SGD")


# =============================================================================
# pay_text parsing
# =============================================================================
@dataclass(frozen=True)
class PayParse:
    """Pay found in free text. `currency` is an ISO code or None (= no marker, assume local)."""
    min: float
    max: float
    currency: str | None
    period: str | None          # explicit unit marker: hour/day/week/month/year, or None
    matched: str


_PRE_TOKENS: dict[str, str] = {
    "US$": "USD", "USD": "USD", "CA$": "CAD", "C$": "CAD", "CAD": "CAD", "AU$": "AUD", "A$": "AUD",
    "AUD": "AUD", "NZ$": "NZD", "NZD": "NZD", "SG$": "SGD", "S$": "SGD", "SGD": "SGD", "R$": "BRL",
    "BRL": "BRL", "MX$": "MXN", "MXN": "MXN", "£": "GBP", "GBP": "GBP", "€": "EUR", "EUR": "EUR",
    "₹": "INR", "INR": "INR", "RS.": "INR", "RS": "INR", "CHF": "CHF", "PLN": "PLN", "ZŁ": "PLN",
    "ZAR": "ZAR", "$": "$",
}
_POST_CODES = ("USD", "EUR", "GBP", "INR", "CAD", "AUD", "NZD", "SGD", "CHF", "PLN", "ZAR", "BRL", "MXN",
               "zł", "€", "£")
_MULT: dict[str, float] = {"k": 1e3, "lpa": 1e5, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5,
                           "l": 1e5, "crore": 1e7, "crores": 1e7, "cr": 1e7}
_INR_MULTS = frozenset({"lpa", "lakh", "lakhs", "lac", "lacs", "l", "crore", "crores", "cr"})


def _alt(tokens: Any) -> str:
    return "|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True))


_ATOM = re.compile(
    rf"(?<![A-Za-z0-9.,])"
    rf"(?:(?P<pre>{_alt(_PRE_TOKENS)})\s?)?"
    rf"(?P<num>\d(?:[\d,.   ]*\d)?)"
    rf"(?:\s?(?P<mult>lpa|lakhs?|lacs?|crores?|cr|k|l)(?![a-z]))?"
    rf"(?:\s?(?P<post>{_alt(_POST_CODES)})(?![a-z]))?",
    re.I,
)
_RANGE_JOIN = re.compile(r"^\s*(?:-|~|to|and)\s*$", re.I)
_NOT_PAY_AFTER = re.compile(
    r"^\s*\+?\s*(?:years?|yrs?|months?|mos?|weeks?|wks?|days?|hours?|hrs?|minutes?|mins?|%|percent"
    r"|employees|people|staff|positions?|openings?|roles?|locations?|offices?|countries)\b|^\s*%",
    re.I,
)
_PAY_KEYWORD = re.compile(
    r"salary|pay|compensation|ctc|stipend|wage|remuneration|package|earn|base|rate|"
    r"per\s+(?:hour|annum|year|month|week|day)|annually|hourly|monthly|lpa",
    re.I,
)
_PERIOD = re.compile(
    r"(?P<hour>per\s+h(?:ou)?r\b|an?\s+hour\b|/\s*h(?:ou)?r\b|/\s*h\b|hourly)"
    r"|(?P<day>per\s+day\b|a\s+day\b|/\s*day\b|daily)"
    r"|(?P<week>per\s+week\b|a\s+week\b|/\s*w(?:ee)?k\b|weekly)"
    r"|(?P<month>per\s+month\b|a\s+month\b|/\s*mo(?:nth)?\b|monthly|per\s+mensem|\bp\.\s?m\.)"
    r"|(?P<year>per\s+annum|per\s+year\b|a\s+year\b|/\s*(?:yr|year|annum)\b|\bp\.\s?a\.?|\bpa\b|annually"
    r"|annual|yearly|\blpa\b|lakhs?\s+per\s+annum)",
    re.I,
)
_401K = re.compile(r"\b401\s*\(?k\)?", re.I)
_DASHES = re.compile(r"[‐-―−]")


def _parse_num(s: str) -> float | None:
    """'163,500' / '1,20,000' / '60.000' / '35.50' / '35,50' -> float; None if malformed."""
    s = re.sub(r"[   ]", "", s)
    if "," in s and "." in s:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        s = s.replace("." if dec == "," else ",", "").replace(dec, ".")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):      # "35,50" decimal comma
            s = s.replace(",", ".")
        elif len(parts[-1]) == 3 and all(len(p) in (2, 3) for p in parts[1:]):
            s = s.replace(",", "")
        else:
            return None
    elif "." in s:
        parts = s.split(".")
        if len(parts) > 2 or len(parts[1]) == 3:
            if not all(len(p) == 3 for p in parts[1:]):
                return None
            s = s.replace(".", "")
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _dollar_local() -> tuple[str, ...]:
    return tuple(salary_rules().get("currency", {}).get("dollar_local", _DEFAULT_DOLLAR_LOCAL))


def _currency(tok: str | None, local: str) -> str | None:
    if not tok:
        return None
    code = _PRE_TOKENS.get(tok.upper()) or _PRE_TOKENS.get(tok)
    if code == "$":
        return local if local in _dollar_local() else "USD"
    return code


def _find_period(text: str, start: int, end: int) -> str | None:
    """Nearest explicit unit marker: first one within 60 chars after the amount, else the last within 40 before."""
    after = list(_PERIOD.finditer(text[end:end + 60]))
    if after:
        return after[0].lastgroup
    before = list(_PERIOD.finditer(text[max(0, start - 40):start]))
    return before[-1].lastgroup if before else None


@dataclass
class _Atom:
    start: int
    end: int
    value: float
    raw_value: float
    currency: str | None
    mult: str | None
    has_sep: bool


def _atoms(text: str, local: str) -> list[_Atom]:
    out: list[_Atom] = []
    for m in _ATOM.finditer(text):
        v = _parse_num(m.group("num"))
        if v is None:
            continue
        mult = (m.group("mult") or "").lower() or None
        cur = _currency(m.group("pre"), local) or _currency(m.group("post"), local)
        # "₹1,20,000 LPA": a full amount followed by a multiplier word -> the word is a marker only
        factor = 1.0 if v >= 1000 else _MULT.get(mult or "", 1.0)
        out.append(_Atom(m.start(), m.end(), v * factor, v, cur, mult,
                         bool(re.search(r"[,.   ]", m.group("num")))))
    return out


def parse_pay_text(text: str | None, country: str) -> PayParse | None:
    """Parse min/max/currency/explicit period from a pay sentence (JSearch `pay_text`), or None."""
    if not text:
        return None
    local = COUNTRY_CURRENCY.get(country, "")
    t = _DASHES.sub("-", unicodedata.normalize("NFKC", text))
    t = _401K.sub(" ", t)
    atoms = _atoms(t, local)
    groups: list[tuple[_Atom, _Atom]] = []
    i = 0
    while i < len(atoms):
        a = atoms[i]
        if i + 1 < len(atoms) and _RANGE_JOIN.match(t[a.end:atoms[i + 1].start]):
            groups.append((a, atoms[i + 1]))
            i += 2
        else:
            groups.append((a, a))
            i += 1
    has_kw = bool(_PAY_KEYWORD.search(t))
    best: tuple[_Atom, _Atom] | None = None
    for a, b in groups:
        marked = bool(a.currency or b.currency or a.mult or b.mult)
        if not marked and _NOT_PAY_AFTER.match(t[b.end:]):
            continue
        if not marked and a is b and not a.has_sep and 1900 <= a.raw_value <= 2100:
            continue                                         # a year, not pay
        if marked:
            best = (a, b)
            break
        if best is None and has_kw and a.value > 0:
            best = (a, b)
    if best is None:
        return None
    a, b = best
    lo, hi = a.value, b.value
    if a is not b and a.mult is None and b.mult is not None and not a.has_sep and a.raw_value < 1000:
        lo = a.raw_value * _MULT[b.mult]                    # "45-55k", "6-9 LPA"
    currency = a.currency or b.currency
    mults = {a.mult, b.mult} - {None}
    if currency is None and mults & _INR_MULTS:
        currency = "INR"
    period = "year" if "lpa" in mults else _find_period(t, a.start, b.end)
    return PayParse(min=lo, max=hi, currency=currency, period=period, matched=t[a.start:b.end])


def _text_period(texts: list[str | None], country: str) -> str | None:
    """Explicit unit marker for a structured salary: from a parse of the texts, else any marker in them."""
    for tx in texts:
        pp = parse_pay_text(tx, country)
        if pp and pp.period:
            return pp.period
    for tx in texts:
        if tx:
            m = _PERIOD.search(tx)
            if m:
                return m.lastgroup
    return None


def _text_currency(texts: list[str | None], country: str) -> str | None:
    for tx in texts:
        pp = parse_pay_text(tx, country)
        if pp and pp.currency:
            return pp.currency
    return None


# =============================================================================
# period resolution (§4.6B step 5)
# =============================================================================
def _bands_for(currency: str) -> dict[str, dict[str, float]] | None:
    rules = salary_rules()
    for group, members in rules.get("groups", {}).items():
        if currency in members:
            return rules.get("bands", {}).get(group)
    return None


def _bounds_for(currency: str) -> tuple[float, float] | None:
    b = salary_rules().get("bounds", {}).get(currency)
    return (float(b[0]), float(b[1])) if b else None


def classify_band(value: float, bands: dict[str, dict[str, float]] | None) -> str | None:
    """Magnitude band for a point value: hour/day/month/year, or None (gap or no bands)."""
    if not bands:
        return None
    for period in ("year", "month", "day", "hour"):
        b = bands.get(period)
        if b and value >= b["min"] and ("max" not in b or value < b["max"]):
            return period
    return None


def _in_bounds(annual: float, bounds: tuple[float, float] | None) -> bool:
    return bounds is None or bounds[0] <= annual <= bounds[1]


def resolve_period(point: float, source_period: str | None, marker: str | None, tag: str | None,
                   bands: dict[str, dict[str, float]] | None, bounds: tuple[float, float] | None
                   ) -> tuple[str | None, bool]:
    """(period or None for AMBIGUOUS_PERIOD, period_conflict). Source period, then (a) annual band,
    (b) marker/tag if its annualised value is in bounds, (c) magnitude band."""
    band = classify_band(point, bands)

    def ok(p: str) -> bool:
        return _in_bounds(point * PERIOD_MULT[p], bounds)

    if source_period and ok(source_period):
        return source_period, band is not None and band != source_period
    if band == "year":
        return "year", any(x and x != "year" for x in (source_period, marker, tag))
    cand = marker or tag
    if cand and ok(cand):
        return cand, band is not None and band != cand
    if band is None:
        return None, False
    return band, cand is not None and cand != band


# =============================================================================
# compute_salary (§4.6B steps 1-13)
# =============================================================================
def _clean_period(p: str | None) -> str | None:
    return p if p and p != "unspecified" else None


def compute_salary(relevant: list[Posting], labels: dict[str, PostingLabel], country: str,
                   seniority: str | None = None, requested_currency: str | None = None) -> SalaryStats:
    """Annual pay band of R in the local currency (§4.6B)."""
    local = COUNTRY_CURRENCY.get(country, "")
    bands, bounds = _bands_for(local), _bounds_for(local)
    excl = {r: 0 for r in EXCLUSION_REASONS}
    conflicts = disclosed = swapped = ranges = 0
    periods_used: set[str] = set()
    valid: list[tuple[Posting, float]] = []

    for p in relevant:
        label = labels.get(p.id)
        tag = _clean_period(label.pay_period) if label else None
        src_period = _clean_period(p.salary_period)
        has_struct = p.salary_min is not None or p.salary_max is not None
        texts = [p.pay_text, p.salary_snippet, p.snippet]
        lo = hi = None
        currency: str | None = None
        marker: str | None = None
        if has_struct and not p.salary_is_predicted:
            lo, hi = p.salary_min, p.salary_max
            currency = p.salary_currency or _text_currency([p.pay_text, p.salary_snippet], country)
            marker = _text_period(texts, country)
        else:
            pp = parse_pay_text(p.pay_text, country) or parse_pay_text(p.salary_snippet, country)
            if pp is not None:
                lo, hi = pp.min, pp.max
                currency = p.salary_currency or pp.currency
                marker = pp.period
            elif has_struct:
                excl["PREDICTED"] += 1
                continue
            else:
                excl["MISSING"] += 1
                continue
        disclosed += 1

        nums = [v for v in (lo, hi) if v is not None]
        if not nums or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in nums):
            excl["INVALID"] += 1
            continue
        if len(nums) == 2:
            if nums[0] > nums[1]:
                swapped += 1
            if nums[0] != nums[1]:
                ranges += 1
        point = sum(nums) / len(nums)

        if currency and currency != local:
            excl["FOREIGN_CURRENCY"] += 1
            continue

        period, conflict = resolve_period(point, src_period, marker, tag, bands, bounds)
        conflicts += int(conflict)
        if period is None:
            excl["AMBIGUOUS_PERIOD"] += 1
            continue
        annual = point * PERIOD_MULT[period]
        if not _in_bounds(annual, bounds):
            excl["OUT_OF_BOUNDS"] += 1
            continue
        periods_used.add(period)
        valid.append((p, annual))

    # step 9: outlier fence, single pass, only when n >= 10
    if len(valid) >= OUTLIER_MIN_N:
        q1, _, q3 = statistics.quantiles([v for _, v in valid], n=4, method="inclusive")
        lo_f, hi_f = q1 - OUTLIER_IQR_K * (q3 - q1), q3 + OUTLIER_IQR_K * (q3 - q1)
        kept = [(p, v) for p, v in valid if lo_f <= v <= hi_f]
        excl["OUTLIER"] += len(valid) - len(kept)
        valid = kept

    # step 10: seniority scope (>= 5 at the requested level)
    value_of = {p.id: v for p, v in valid}
    scoped, fallback = scope_by_seniority([p for p, _ in valid], labels, seniority, SENIORITY_MIN_N_PAY)
    note = None
    if fallback:
        k = sum(1 for p, _ in valid if (lb := labels.get(p.id)) is not None and lb.seniority == seniority)
        note = fallback_note("pay", k)
    used = [(p, value_of[p.id]) for p in scoped]
    values = [v for _, v in used]
    n_used = len(values)

    assumptions = [_ASSUMPTION_TEXT[x] for x in ("hour", "day", "week", "month") if x in periods_used]
    if ranges:
        assumptions.append("advertised range midpoint used as the point value")
    if swapped:
        assumptions.append(f"salary min > max swapped in {swapped} posting(s)")

    employers = Counter(norm_company(p.company) for p, _ in used if not is_undisclosed(p.company))
    stats = SalaryStats(
        currency=local,
        n_relevant=len(relevant),
        n_disclosed=disclosed,
        disclosure_pct=round(100 * disclosed / len(relevant), 1) if relevant else 0.0,
        n_used=n_used,
        insufficient=n_used < SALARY_MIN_N,
        exclusions=excl,
        period_conflicts=conflicts,
        seniority_fallback=fallback,
        seniority_note=note,
        distinct_employers_used=len(employers),
        max_employer_share_used=round(100 * max(employers.values()) / n_used, 1) if employers and n_used else 0.0,
        assumptions=assumptions,
        currency_note=(f"Pay is shown in {local}, the local currency; {requested_currency.upper()} was "
                       f"requested and values are not converted"
                       if requested_currency and requested_currency.upper() != local else None),
        evidence_ids=[p.id for p, _ in used][:MAX_EVIDENCE_IDS],
    )
    if n_used >= SALARY_MIN_N:
        q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
        stats.median, stats.p25, stats.p75 = round(q2), round(q1), round(q3)
        stats.iqr = round(q3 - q1)
        stats.min, stats.max = round(min(values)), round(max(values))
    return stats
