"""`JobSource` adapter interface (ADR-05 rev 4.2). FROZEN CONTRACT.

Each adapter maps its API response into `Posting` records so the tool, graph, analytics and
brief never depend on the source. Adapters own HTTP, retries, cache, throttle and error mapping;
the `search_jobs` tool (tools/search.py) owns the budget gate and the ToolMessage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from scout.schemas import DataSource, Posting
from scout.settings import get_settings


@dataclass(frozen=True)
class SourceQuery:
    title: str
    country: str
    where: str | None = None
    page: int = 1                   # logical page of the tool (JSearch maps it to 3 source pages)
    max_days_old: int = 60
    title_only: bool = True


@dataclass
class SourceResult:
    ok: bool                        # the source answered with a results list
    postings: list[Posting] = field(default_factory=list)
    total: int | None = None        # market total for the query (None on JSearch)
    has_more_pages: bool = False
    http_attempts: int = 0          # real HTTP requests made, retries included
    cached: bool = False
    error_code: str | None = None   # AUTH_FAILED, QUOTA_EXHAUSTED, RATE_LIMITED, UPSTREAM_ERROR, TIMEOUT,
                                    # NETWORK_ERROR, BAD_REQUEST, MALFORMED_RESPONSE
    warnings: list[str] = field(default_factory=list)  # e.g. SKIPPED_3_BAD_RESULTS


class JobSource(Protocol):
    name: str                       # "jsearch" | "adzuna"
    snippets_only: bool             # Adzuna True (skills <= Medium); JSearch False
    supported_countries: tuple[str, ...]

    def search(self, query: SourceQuery, pass_no: int) -> SourceResult: ...

    def data_source(self) -> DataSource: ...


FATAL_ERRORS = frozenset({"AUTH_FAILED", "QUOTA_EXHAUSTED", "RATE_LIMITED"})

_override: JobSource | None = None


def set_job_source(src: JobSource | None) -> None:
    """Test hook."""
    global _override
    _override = src


def get_job_source() -> JobSource:
    if _override is not None:
        return _override
    name = get_settings().scout_job_source
    if name == "adzuna":
        from scout.tools.adzuna import AdzunaSource

        return AdzunaSource()
    from scout.tools.jsearch import JSearchSource

    return JSearchSource()


def data_source_for(name: str) -> DataSource:
    if name == "adzuna":
        return DataSource(name="The Adzuna API", url="https://www.adzuna.com",
                          attribution_text="Powered by The Adzuna API")
    return DataSource(name="JSearch (Google for Jobs) via RapidAPI",
                      url="https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch",
                      attribution_text="Job data: JSearch (Google for Jobs) via RapidAPI")
