"""JSearch (Google for Jobs via RapidAPI) adapter: the default `JobSource` (ADR-05 rev 4.2, probe log 26).

`GET https://{jsearch_host}/search-v2`. One logical tool page = `JSEARCH_PAGES_PER_CALL` source pages.
JSearch has no 60/90-day filter, so postings older than the window are dropped here (undated kept).
Structured salary is almost always null, so the pay sentence is kept as `Posting.pay_text`.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

import httpx

from scout.constants import (
    COUNTRY_NAMES,
    JSEARCH_PAGES_PER_CALL,
    MAX_PAGE,
    PAY_TEXT_MAX_CHARS,
    SNIPPET_MAX_CHARS,
    SUPPORTED_COUNTRIES,
)
from scout.schemas import DataSource, PayPeriod, Posting
from scout.settings import get_settings
from scout.tools.http import HttpClient, query_key
from scout.tools.sources import SourceQuery, SourceResult, data_source_for

FULL_PAGE_MIN = 24  # has_more_pages when a 3-page call returned >= 24 postings (probe log)

_PERIODS: dict[str, PayPeriod] = {"HOUR": "hour", "YEAR": "year", "MONTH": "month",
                                  "WEEK": "week", "DAY": "day"}

# ---- text helpers (shared with adzuna.py) -----------------------------------------
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_CODES = r"USD|GBP|EUR|INR|CAD|AUD|NZD|SGD|ZAR|BRL|MXN|PLN|CHF"
_PAY = re.compile(
    rf"(?:[$£€₹]|R\$|\bRs\.?|\b(?:{_CODES})\b)\s?\d"                          # symbol/code then digits
    rf"|\d[\d,.]*\s?(?:k\s?)?(?:{_CODES})\b"                                   # digits then code
    r"|\d[\d.,\s-]{0,12}(?:LPA|L\.P\.A|lakhs?|lacs?)\b"                          # Indian LPA / lakh
    r"|\d[\d,.]*\s*(?:per\s+hour|/\s?hr\b|/\s?hour|an\s+hour)"                   # hourly
    r"|\b(?:salary|pay\s+range|compensation)\b[^.\n\d]{0,40}\d",               # salary ... number
    re.IGNORECASE,
)
_PAY_LEAD = 100  # chars kept before the pay mention


def strip_html(text: str | None) -> str:
    """Remove tags, unescape entities, collapse whitespace."""
    if not text:
        return ""
    return _WS.sub(" ", html.unescape(_TAG.sub(" ", text))).strip()


def cut(text: str, limit: int) -> str:
    """Trim to `limit` chars on a word boundary where possible."""
    if len(text) <= limit:
        return text
    head = text[:limit]
    sp = head.rfind(" ")
    return (head[:sp] if sp > limit * 0.6 else head).rstrip()


def extract_pay_text(description: str | None) -> str | None:
    """Window (<= PAY_TEXT_MAX_CHARS) around the first pay mention in the FULL text (§4.6B input)."""
    text = strip_html(description)
    m = _PAY.search(text)
    if not m:
        return None
    start = max(0, m.start() - _PAY_LEAD)
    # snap to a sentence start inside the lead, if any
    for sep in (". ", "! ", "? ", ": "):
        i = text.rfind(sep, start, m.start())
        if i != -1:
            start = i + len(sep)
            break
    return cut(text[start:].strip(), PAY_TEXT_MAX_CHARS) or None


def parse_dt(value: Any) -> datetime | None:
    """ISO-8601 string (Z allowed) or epoch seconds -> aware UTC datetime."""
    if value is None or value == "":
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (ValueError, OverflowError, OSError):
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def to_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # drop NaN


def drop_old(postings: list[Posting], max_days_old: int, now: datetime) -> list[Posting]:
    """Keep postings within the window; undated ones are kept (unknown recency bucket)."""
    cutoff = now - timedelta(days=max_days_old)
    return [p for p in postings if p.created is None or p.created >= cutoff]


# ---- adapter ---------------------------------------------------------------------
def _jobs(body: Any) -> list[Any] | None:
    data = body.get("data") if isinstance(body, dict) else None
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("jobs"), list):
        return data["jobs"]
    return None


def _valid(body: Any) -> bool:
    return isinstance(body, dict) and body.get("status") == "OK" and _jobs(body) is not None


def _quota_exhausted(resp: httpx.Response) -> bool:
    if resp.headers.get("x-ratelimit-requests-remaining", "").strip() == "0":
        return True
    try:
        return "quota" in resp.text.lower()
    except Exception:  # noqa: BLE001
        return False


class JSearchSource:
    """`JobSource` for JSearch (ADR-05 rev 4.2)."""

    name = "jsearch"
    snippets_only = False
    supported_countries: tuple[str, ...] = SUPPORTED_COUNTRIES

    def __init__(self, http: HttpClient | None = None,
                 now: Callable[[], datetime] | None = None) -> None:
        self.http = http or HttpClient("jsearch")
        self.now = now or (lambda: datetime.now(timezone.utc))

    def data_source(self) -> DataSource:
        return data_source_for("jsearch")

    def build_params(self, q: SourceQuery) -> dict[str, Any]:
        where = q.where or COUNTRY_NAMES.get(q.country, q.country)
        return {
            "query": f"{q.title} in {where}",
            "country": q.country,
            "page": (q.page - 1) * JSEARCH_PAGES_PER_CALL + 1,
            "num_pages": JSEARCH_PAGES_PER_CALL,
            "date_posted": "month" if q.max_days_old <= 30 else "all",
        }

    def request_key(self, query: SourceQuery) -> str:
        """What JSearch actually receives: title_only is ignored and windows > 30 days all map to "all"."""
        where = (query.where or "").strip().lower()
        posted = "month" if query.max_days_old <= 30 else "all"
        return f"jsearch|{query.country}|{query.title.strip().lower()}|{where}|{query.page}|{posted}"

    def search(self, query: SourceQuery, pass_no: int) -> SourceResult:
        s = get_settings()
        if s.rapidapi_key is None or not s.rapidapi_key.get_secret_value():
            return SourceResult(ok=False, error_code="AUTH_FAILED")
        params = self.build_params(query)
        out = self.http.get_json(
            f"https://{s.jsearch_host}/search-v2", params=params,
            headers={"x-rapidapi-host": s.jsearch_host,
                     "x-rapidapi-key": s.rapidapi_key.get_secret_value(),
                     "Accept": "application/json"},
            cache_params=params, validator=_valid, quota_check=_quota_exhausted)
        if not out.ok:
            return SourceResult(ok=False, http_attempts=out.http_attempts, error_code=out.error_code)
        raw = _jobs(out.body) or []
        key = query_key(query.country, query.title, query.where, query.page, query.max_days_old,
                        query.title_only)
        postings, bad = [], 0
        for item in raw:
            try:
                p = map_job(item, key, pass_no) if isinstance(item, dict) else None
            except (ValueError, TypeError):  # pydantic ValidationError is a ValueError
                p = None
            if p is None:
                bad += 1
            else:
                postings.append(p)
        postings = drop_old(postings, query.max_days_old, self.now())
        return SourceResult(
            ok=True, postings=postings, total=None,
            has_more_pages=len(raw) >= FULL_PAGE_MIN and query.page < MAX_PAGE,
            http_attempts=out.http_attempts, cached=out.cached,
            warnings=[f"SKIPPED_{bad}_BAD_RESULTS"] if bad else [])


def map_job(j: dict[str, Any], key: str, pass_no: int) -> Posting | None:
    """One JSearch job -> `Posting`; None when id or title is missing."""
    jid, title = j.get("job_id"), j.get("job_title")
    if not jid or not title or not str(title).strip():
        return None
    city, state, country = j.get("job_city"), j.get("job_state"), j.get("job_country")
    display = j.get("job_location") or ", ".join(x for x in (city, state) if x)
    created_val = j.get("job_posted_at_datetime_utc") or j.get("job_posted_at_timestamp")
    period = j.get("job_salary_period")
    return Posting(
        id=str(jid),
        title=str(title).strip(),
        company=j.get("employer_name") or None,
        location_display=display or "",
        location_area=[str(x) for x in (country, state, city) if x],
        snippet=cut(strip_html(j.get("job_description")), SNIPPET_MAX_CHARS),
        pay_text=extract_pay_text(j.get("job_description")),
        created=parse_dt(created_val),
        created_raw=str(created_val) if created_val not in (None, "") else None,
        url=j.get("job_apply_link") or j.get("job_google_link") or "",
        salary_min=to_float(j.get("job_min_salary")),
        salary_max=to_float(j.get("job_max_salary")),
        salary_currency=j.get("job_salary_currency") or None,
        salary_period=_PERIODS.get(str(period).upper()) if period else None,
        contract_time=j.get("job_employment_type") or None,
        is_remote=j.get("job_is_remote") if isinstance(j.get("job_is_remote"), bool) else None,
        publisher=j.get("job_publisher") or None,
        source="jsearch",
        query_key=key,
        fetched_pass=pass_no,
    )
