"""Adzuna adapter: the optional `JobSource` (ADR-05 table, §4.5). Offline-tested only (account pending).

`GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}`, `app_id`/`app_key` as query
parameters (never in the cache key), 50 results per page, snippets only.
"""

from __future__ import annotations

from typing import Any

from scout.constants import (
    ADZUNA_PAGE_SIZE,
    ADZUNA_SNIPPET_MAX_CHARS,
    MAX_PAGE,
    SUPPORTED_COUNTRIES,
)
from scout.schemas import DataSource, Posting
from scout.settings import get_settings
from scout.tools.http import HttpClient, query_key
from scout.tools.jsearch import cut, extract_pay_text, parse_dt, strip_html, to_float
from scout.tools.sources import SourceQuery, SourceResult, data_source_for

BASE_URL = "https://api.adzuna.com/v1/api/jobs"


def _valid(body: Any) -> bool:
    return isinstance(body, dict) and isinstance(body.get("results"), list)


def is_predicted(value: Any) -> bool:
    """`salary_is_predicted` is truthy for 1 / "1" / True / "true" (ADR-05)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    return str(value).strip().lower() in ("1", "true")


class AdzunaSource:
    """`JobSource` for the Adzuna API (ADR-05)."""

    name = "adzuna"
    snippets_only = True
    supported_countries: tuple[str, ...] = SUPPORTED_COUNTRIES

    def __init__(self, http: HttpClient | None = None) -> None:
        self.http = http or HttpClient("adzuna")

    def data_source(self) -> DataSource:
        return data_source_for("adzuna")

    def build_params(self, q: SourceQuery) -> dict[str, Any]:
        """Search parameters without credentials (also the cache key)."""
        p: dict[str, Any] = {"results_per_page": ADZUNA_PAGE_SIZE, "max_days_old": q.max_days_old,
                             "sort_by": "relevance"}
        if q.title_only:
            p["title_only"] = q.title
        else:
            p["what"] = q.title
        if q.where:
            p["where"] = q.where
        return p

    def search(self, query: SourceQuery, pass_no: int) -> SourceResult:
        s = get_settings()
        if not (s.adzuna_app_id and s.adzuna_app_key and s.adzuna_app_id.get_secret_value()
                and s.adzuna_app_key.get_secret_value()):
            return SourceResult(ok=False, error_code="AUTH_FAILED")
        params = self.build_params(query)
        url = f"{BASE_URL}/{query.country}/search/{query.page}"
        out = self.http.get_json(
            url,
            params={"app_id": s.adzuna_app_id.get_secret_value(),
                    "app_key": s.adzuna_app_key.get_secret_value(), **params},
            headers={"Accept": "application/json"},
            cache_params={"country": query.country, "page": query.page, **params},
            validator=_valid)
        if not out.ok:
            return SourceResult(ok=False, http_attempts=out.http_attempts, error_code=out.error_code)
        key = query_key(query.country, query.title, query.where, query.page, query.max_days_old,
                        query.title_only)
        postings, bad = [], 0
        for item in out.body["results"]:
            p = map_result(item, key, pass_no) if isinstance(item, dict) else None
            if p is None:
                bad += 1
            else:
                postings.append(p)
        count = out.body.get("count")
        total = int(count) if isinstance(count, (int, float)) else None
        return SourceResult(
            ok=True, postings=postings, total=total,
            has_more_pages=total is not None and query.page * ADZUNA_PAGE_SIZE < total
            and query.page < MAX_PAGE,
            http_attempts=out.http_attempts, cached=out.cached,
            warnings=[f"SKIPPED_{bad}_BAD_RESULTS"] if bad else [])


def map_result(r: dict[str, Any], key: str, pass_no: int) -> Posting | None:
    """One Adzuna result -> `Posting`; None when id or title is missing."""
    rid, title = r.get("id"), r.get("title")
    if rid in (None, "") or not title or not strip_html(str(title)):
        return None
    loc = r.get("location") or {}
    company = (r.get("company") or {}).get("display_name")
    category = (r.get("category") or {}).get("label")
    area = loc.get("area") if isinstance(loc.get("area"), list) else []
    return Posting(
        id=str(rid),
        title=strip_html(str(title)),
        company=company or None,
        location_display=loc.get("display_name") or "",
        location_area=[str(a) for a in area if a],
        snippet=cut(strip_html(r.get("description")), ADZUNA_SNIPPET_MAX_CHARS),
        pay_text=extract_pay_text(r.get("description")),
        created=parse_dt(r.get("created")),
        created_raw=r.get("created"),
        url=r.get("redirect_url") or "",
        salary_min=to_float(r.get("salary_min")),
        salary_max=to_float(r.get("salary_max")),
        salary_is_predicted=is_predicted(r.get("salary_is_predicted")),
        contract_time=r.get("contract_time") or None,
        category=category or None,
        source="adzuna",
        query_key=key,
        fetched_pass=pass_no,
    )
