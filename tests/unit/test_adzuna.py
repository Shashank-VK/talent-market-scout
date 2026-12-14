"""Adzuna adapter (ADR-05 table, §4.5). Offline only: the account is not approved yet."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
import respx

from scout.constants import ADZUNA_SNIPPET_MAX_CHARS
from scout.settings import get_settings
from scout.tools import http as http_mod
from scout.tools.adzuna import AdzunaSource, is_predicted
from scout.tools.http import HttpClient
from scout.tools.sources import SourceQuery

FIX = Path(__file__).resolve().parents[1] / "fixtures"
BASE = "https://api.adzuna.com/v1/api/jobs"


def load(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _reset():
    http_mod.reset_throttle()
    yield
    http_mod.reset_throttle()


@pytest.fixture
def src() -> AdzunaSource:
    t = {"now": 0.0}
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        t["now"] += s

    client = HttpClient("adzuna", sleep=sleep, clock=lambda: t["now"], wall=lambda: t["now"],
                        rng=lambda: 0.0)
    s = AdzunaSource(http=client)
    s.sleeps = sleeps  # type: ignore[attr-defined]
    return s


Q = SourceQuery(title="Data Analyst", country="in", where="Bangalore", page=1, max_days_old=60)


@respx.mock
def test_request_shape_title_only(src):
    route = respx.get(f"{BASE}/in/search/1").mock(return_value=httpx.Response(200, json=load("adzuna_in_search.json")))
    src.search(Q, 1)
    req = route.calls.last.request
    p = dict(req.url.params)
    assert p["app_id"] == "test-key" and p["app_key"] == "test-key"
    assert p["results_per_page"] == "50" and p["max_days_old"] == "60" and p["sort_by"] == "relevance"
    assert p["title_only"] == "Data Analyst" and "what" not in p and p["where"] == "Bangalore"
    assert req.headers["accept"] == "application/json"


@respx.mock
def test_request_shape_what_country_wide(src):
    route = respx.get(f"{BASE}/in/search/2").mock(return_value=httpx.Response(200, json=load("adzuna_in_search.json")))
    src.search(SourceQuery(title="Data Analyst", country="in", page=2, title_only=False), 1)
    p = dict(route.calls.last.request.url.params)
    assert p["what"] == "Data Analyst" and "title_only" not in p and "where" not in p


@respx.mock
def test_mapping(src):
    respx.get(f"{BASE}/in/search/1").mock(return_value=httpx.Response(200, json=load("adzuna_in_search.json")))
    res = src.search(Q, 3)
    assert res.ok and res.total == 1840 and res.has_more_pages
    assert res.warnings == ["SKIPPED_1_BAD_RESULTS"] and len(res.postings) == 4
    by = {p.id: p for p in res.postings}
    p1 = by["5001"]
    assert p1.title == "Senior Data Analyst" and p1.salary_is_predicted is True
    assert p1.company == "Synthetic Co 1" and p1.location_display == "Bangalore, Karnataka"
    assert p1.location_area == ["India", "Karnataka", "Bangalore"]
    assert p1.created == datetime(2026, 12, 1, 10, tzinfo=timezone.utc)
    assert p1.created_raw == "2026-12-01T10:00:00Z"
    assert p1.url.endswith("/5001") and p1.contract_time == "full_time" and p1.category == "IT Jobs"
    assert (p1.salary_min, p1.salary_max) == (600000.0, 900000.0)
    assert p1.source == "adzuna" and p1.fetched_pass == 3 and p1.query_key == "in|data analyst|bangalore|1|60|1"
    p2 = by["5002"]
    assert p2.salary_is_predicted is True and "<b>" not in p2.snippet
    assert len(p2.snippet) <= ADZUNA_SNIPPET_MAX_CHARS
    p4 = by["5004"]
    assert p4.salary_is_predicted is False and p4.company is None and p4.location_area == []
    assert p4.salary_min is None
    assert by["5005"].salary_is_predicted is False


@respx.mock
def test_has_more_false_when_count_reached(src):
    respx.get(f"{BASE}/in/search/3").mock(return_value=httpx.Response(200, json=load("adzuna_last_page.json")))
    res = src.search(SourceQuery(title="Data Analyst", country="in", page=3), 1)
    assert res.ok and res.total == 120 and not res.has_more_pages   # 3*50 >= 120


@respx.mock
def test_has_more_false_on_page_5(src):
    respx.get(f"{BASE}/in/search/5").mock(return_value=httpx.Response(200, json=load("adzuna_in_search.json")))
    assert not src.search(SourceQuery(title="Data Analyst", country="in", page=5), 1).has_more_pages


@pytest.mark.parametrize("v,want", [(1, True), ("1", True), (True, True), ("true", True), ("True", True),
                                    (0, False), ("0", False), (False, False), (None, False), ("", False)])
def test_is_predicted(v, want):
    assert is_predicted(v) is want


@respx.mock
def test_missing_results_malformed(src):
    route = respx.get(f"{BASE}/in/search/1").mock(return_value=httpx.Response(200, json={"_note": "synthetic", "count": 3}))
    res = src.search(Q, 1)
    assert res.error_code == "MALFORMED_RESPONSE" and route.call_count == 1


@respx.mock
def test_html_on_4xx_is_bad_request_without_json_parse(src):
    html = (FIX / "html_error.html").read_text(encoding="utf-8")
    respx.get(f"{BASE}/in/search/1").mock(return_value=httpx.Response(404, text=html, headers={"content-type": "text/html"}))
    assert src.search(Q, 1).error_code == "BAD_REQUEST"


@respx.mock
def test_401_and_429(src):
    respx.get(f"{BASE}/in/search/1").mock(return_value=httpx.Response(401, text="unauthorised"))
    assert src.search(Q, 1).error_code == "AUTH_FAILED"
    http_mod.reset_throttle()
    route = respx.get(f"{BASE}/in/search/1").mock(return_value=httpx.Response(429, headers={"Retry-After": "2"}))
    before = route.call_count
    res = src.search(Q, 1)
    assert res.error_code == "RATE_LIMITED" and res.http_attempts == 3 and route.call_count - before == 3


@respx.mock
def test_cache_key_without_credentials(src):
    route = respx.get(f"{BASE}/in/search/1").mock(return_value=httpx.Response(200, json=load("adzuna_in_search.json")))
    src.search(Q, 1)
    res = src.search(Q, 1)
    assert route.call_count == 1 and res.cached
    files = list(get_settings().scout_cache_dir.rglob("*.json"))
    assert len(files) == 1 and "test-key" not in files[0].read_text(encoding="utf-8")


@respx.mock
def test_throttle_2_5s(src):
    respx.get(f"{BASE}/in/search/1").mock(return_value=httpx.Response(200, json=load("adzuna_in_search.json")))
    src.search(Q, 1)
    src.search(SourceQuery(title="BI Analyst", country="in"), 1)
    assert src.sleeps == [2.5]  # type: ignore[attr-defined]


def test_protocol_attributes():
    s = AdzunaSource()
    assert s.name == "adzuna" and s.snippets_only is True and len(s.supported_countries) == 19
    assert s.data_source().attribution_text == "Powered by The Adzuna API"
