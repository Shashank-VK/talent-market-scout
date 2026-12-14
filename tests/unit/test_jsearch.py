"""JSearch adapter + shared HTTP client (ADR-05 rev 4.2, §4.5 retry table; UT-TOOL-05…09 at adapter level).

Offline: respx mocks HTTP, sleep/clock are fakes, fixtures are synthetic.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
import respx
from fakes import FROZEN_NOW

from scout.constants import PAY_TEXT_MAX_CHARS, RETRY_AFTER_CAP_S, SNIPPET_MAX_CHARS
from scout.settings import get_settings
from scout.tools import http as http_mod
from scout.tools.http import HttpClient
from scout.tools.jsearch import JSearchSource, extract_pay_text, map_job
from scout.tools.sources import SourceQuery

FIX = Path(__file__).resolve().parents[1] / "fixtures"
URL = "https://jsearch.p.rapidapi.com/search-v2"


def load(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


class FakeTime:
    """Fake monotonic + wall clock; sleep advances both instantly."""

    def __init__(self) -> None:
        self.t = 1_000_000.0
        self.sleeps: list[float] = []

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s

    def clock(self) -> float:
        return self.t


@pytest.fixture(autouse=True)
def _reset_throttle():
    http_mod.reset_throttle()
    yield
    http_mod.reset_throttle()


@pytest.fixture
def ft() -> FakeTime:
    return FakeTime()


def make_source(ft: FakeTime) -> JSearchSource:
    client = HttpClient("jsearch", sleep=ft.sleep, clock=ft.clock, wall=ft.clock, rng=lambda: 0.0)
    return JSearchSource(http=client, now=lambda: FROZEN_NOW)


Q = SourceQuery(title="Data Analyst", country="in", where="Bangalore", page=1, max_days_old=60)


def ok_json(body: dict, **headers: str) -> httpx.Response:
    return httpx.Response(200, json=body, headers=headers)


# ---- request shape ------------------------------------------------------------------
@respx.mock
def test_request_params_and_headers(ft):
    route = respx.get(URL).mock(return_value=ok_json(load("jsearch_in_bangalore.json")))
    make_source(ft).search(SourceQuery(title="Data Analyst", country="in", page=2, max_days_old=30), 1)
    req = route.calls.last.request
    p = dict(req.url.params)
    assert p["query"] == "Data Analyst in India"      # where=None -> country name
    assert p["country"] == "in" and p["page"] == "4" and p["num_pages"] == "3"
    assert p["date_posted"] == "month"
    assert req.headers["x-rapidapi-host"] == "jsearch.p.rapidapi.com"
    assert req.headers["x-rapidapi-key"] == "test-key"


@respx.mock
def test_date_posted_all_for_wide_window(ft):
    route = respx.get(URL).mock(return_value=ok_json(load("jsearch_in_bangalore.json")))
    make_source(ft).search(Q, 1)
    p = dict(route.calls.last.request.url.params)
    assert p["query"] == "Data Analyst in Bangalore" and p["date_posted"] == "all" and p["page"] == "1"


# ---- mapping --------------------------------------------------------------------------
@respx.mock
def test_mapping_skip_and_date_filter(ft):
    respx.get(URL).mock(return_value=ok_json(load("jsearch_in_bangalore.json")))
    res = make_source(ft).search(Q, 2)
    assert res.ok and res.total is None and res.http_attempts == 1 and not res.cached
    assert res.warnings == ["SKIPPED_2_BAD_RESULTS"]
    ids = {p.id for p in res.postings}
    assert "SYN-JS-005" not in ids                     # older than 60 days dropped
    assert "SYN-JS-006" in ids                         # undated kept
    assert len(res.postings) == 30 - 2 - 1
    assert res.has_more_pages                          # 30 raw >= 24 and page < 5
    by = {p.id: p for p in res.postings}
    p1 = by["SYN-JS-001"]
    assert p1.source == "jsearch" and p1.fetched_pass == 2
    assert p1.query_key == "in|data analyst|bangalore|1|60|1"
    assert p1.location_area == ["IN", "Karnataka", "Bengaluru"]
    assert p1.location_display == "Bengaluru, Karnataka"
    assert "<" not in p1.snippet and "₹8 - 12 LPA" in p1.snippet
    assert p1.created == datetime(2026, 12, 10, tzinfo=timezone.utc)
    assert p1.created_raw == "2026-12-10T00:00:00.000Z"
    assert p1.url == "https://jobs.example.test/apply/1"
    assert p1.contract_time == "Full-time" and p1.is_remote is False
    p2 = by["SYN-JS-002"]
    assert (p2.salary_min, p2.salary_max, p2.salary_currency, p2.salary_period) == (
        900000.0, 1400000.0, "INR", "year")
    assert by["SYN-JS-006"].created is None and by["SYN-JS-006"].created_raw is None
    p7 = by["SYN-JS-007"]                              # timestamp fallback
    assert p7.created == datetime(2026, 12, 12, tzinfo=timezone.utc) and p7.created_raw == "1797033600"
    p8 = by["SYN-JS-008"]
    assert p8.location_area == ["IN", "Karnataka"] and p8.location_display == "Karnataka"
    assert p8.url.startswith("https://www.google.example.test") and p8.is_remote is True
    assert all(len(p.snippet) <= SNIPPET_MAX_CHARS for p in res.postings)


@respx.mock
def test_data_as_list_and_has_more_false(ft):
    respx.get(URL).mock(return_value=ok_json(load("jsearch_us_data_list.json")))
    res = make_source(ft).search(SourceQuery(title="Backend Engineer", country="us", where="Austin"), 1)
    assert res.ok and len(res.postings) == 5 and not res.has_more_pages
    p = {x.id: x for x in res.postings}["SYN-JS-102"]
    assert p.salary_period == "hour" and p.salary_currency == "USD" and p.salary_min == 55.0


def test_has_more_false_on_last_page(ft):
    body = load("jsearch_in_bangalore.json")
    with respx.mock:
        respx.get(URL).mock(return_value=ok_json(body))
        res = make_source(ft).search(SourceQuery(title="Data Analyst", country="in", page=5), 1)
    assert res.ok and not res.has_more_pages


def test_map_job_period_mapping():
    for raw, want in (("HOUR", "hour"), ("YEAR", "year"), ("MONTH", "month"), ("WEEK", "week"),
                      ("DAY", "day"), ("FORTNIGHT", None), (None, None)):
        p = map_job({"job_id": "x", "job_title": "T", "job_salary_period": raw}, "k", 1)
        assert p.salary_period == want
    assert map_job({"job_id": "x", "job_title": None}, "k", 1) is None


# ---- pay_text ---------------------------------------------------------------------------
@pytest.mark.parametrize("text,needle", [
    ("Great team. The base salary range is $120,000 - $150,000 per year. Apply now.", "$120,000"),
    ("Role in Pune. CTC 8-12 LPA depending on experience.", "LPA"),
    ("Offer: ₹6,00,000 to ₹9,00,000 annually.", "₹6,00,000"),
    ("Hourly contract paying 45 per hour for nights.", "45 per hour"),
    ("Pay is 30/hr with overtime.", "30/hr"),
    ("You will earn 25 an hour.", "25 an hour"),
    ("Salary: 55000 GBP plus pension.", "55000 GBP"),
    ("Compensation is up to 4,500 per month.", "4,500"),
    ("Package of 12 lakh per annum.", "12 lakh"),
    ("We offer EUR 70.000 gross.", "EUR 70.000"),
])
def test_pay_text_found(text, needle):
    got = extract_pay_text(text)
    assert got is not None and needle in got and len(got) <= PAY_TEXT_MAX_CHARS


def test_pay_text_absent_and_window():
    assert extract_pay_text("SQL, Python and dashboards. 5+ years of experience. 401k matching.") is None
    assert extract_pay_text(None) is None
    long = "Filler sentence about culture. " * 50 + "The pay range for this role is $90,000 to $110,000. " + "Tail. " * 80
    got = extract_pay_text(long)
    assert got.startswith("The pay range") and len(got) <= PAY_TEXT_MAX_CHARS


@respx.mock
def test_pay_text_from_full_description_beyond_snippet(ft):
    respx.get(URL).mock(return_value=ok_json(load("jsearch_in_bangalore.json")))
    p = {x.id: x for x in make_source(ft).search(Q, 1).postings}["SYN-JS-009"]
    assert "6,00,000" not in p.snippet                 # beyond the 1,500-char snippet
    assert p.pay_text and "6,00,000" in p.pay_text


# ---- error mapping / retry table ------------------------------------------------------
@respx.mock
def test_401_auth_failed_no_retry(ft):
    route = respx.get(URL).mock(return_value=httpx.Response(401, json={"message": "Invalid API key"}))
    res = make_source(ft).search(Q, 1)
    assert not res.ok and res.error_code == "AUTH_FAILED" and res.http_attempts == 1
    assert route.call_count == 1 and ft.sleeps == []


@respx.mock
def test_403_auth_failed(ft):
    respx.get(URL).mock(return_value=httpx.Response(403, text="forbidden"))
    assert make_source(ft).search(Q, 1).error_code == "AUTH_FAILED"


@respx.mock
def test_429_retry_after_then_success(ft):
    route = respx.get(URL).mock(side_effect=[
        httpx.Response(429, headers={"Retry-After": "3"}, json={"message": "Too many requests"}),
        ok_json(load("jsearch_in_bangalore.json")),
    ])
    res = make_source(ft).search(Q, 1)
    assert res.ok and res.http_attempts == 2 and route.call_count == 2
    assert 3.0 in ft.sleeps


@respx.mock
def test_429_retry_after_capped_then_rate_limited(ft):
    route = respx.get(URL).mock(return_value=httpx.Response(
        429, headers={"Retry-After": "120"}, json={"message": "Too many requests"}))
    res = make_source(ft).search(Q, 1)
    assert res.error_code == "RATE_LIMITED" and res.http_attempts == 3 and route.call_count == 3
    assert ft.sleeps.count(RETRY_AFTER_CAP_S) == 2


@respx.mock
def test_429_without_retry_after_backoff_5_10(ft):
    respx.get(URL).mock(return_value=httpx.Response(429, json={"message": "slow down"}))
    res = make_source(ft).search(Q, 1)
    assert res.error_code == "RATE_LIMITED"
    assert 5.0 in ft.sleeps and 10.0 in ft.sleeps


@respx.mock
def test_429_quota_exhausted_header(ft):
    route = respx.get(URL).mock(return_value=httpx.Response(
        429, headers={"x-ratelimit-requests-remaining": "0"}, json={"message": "Too many requests"}))
    res = make_source(ft).search(Q, 1)
    assert res.error_code == "QUOTA_EXHAUSTED" and route.call_count == 1


@respx.mock
def test_429_quota_exhausted_body(ft):
    respx.get(URL).mock(return_value=httpx.Response(429, json=load("jsearch_quota.json")))
    assert make_source(ft).search(Q, 1).error_code == "QUOTA_EXHAUSTED"


@respx.mock
def test_5xx_backoff_then_upstream_error(ft):
    route = respx.get(URL).mock(return_value=httpx.Response(503, text="unavailable"))
    res = make_source(ft).search(Q, 1)
    assert res.error_code == "UPSTREAM_ERROR" and res.http_attempts == 3 and route.call_count == 3
    assert 1.0 in ft.sleeps and 2.0 in ft.sleeps


@respx.mock
def test_5xx_then_ok_counts_attempts(ft):
    respx.get(URL).mock(side_effect=[httpx.Response(500), ok_json(load("jsearch_in_bangalore.json"))])
    res = make_source(ft).search(Q, 1)
    assert res.ok and res.http_attempts == 2


@respx.mock
def test_timeout_and_network(ft):
    respx.get(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    res = make_source(ft).search(Q, 1)
    assert res.error_code == "TIMEOUT" and res.http_attempts == 3
    http_mod.reset_throttle()
    respx.get(URL).mock(side_effect=httpx.ConnectError("dns"))
    res = make_source(ft).search(SourceQuery(title="Other", country="in"), 1)
    assert res.error_code == "NETWORK_ERROR" and res.http_attempts == 3


@respx.mock
@pytest.mark.parametrize("status", [400, 404, 422])
def test_bad_request(ft, status):
    route = respx.get(URL).mock(return_value=httpx.Response(status, json={"message": "bad"}))
    res = make_source(ft).search(Q, 1)
    assert res.error_code == "BAD_REQUEST" and route.call_count == 1


@respx.mock
def test_html_body_malformed_one_retry_not_cached(ft):
    html = (FIX / "html_error.html").read_text(encoding="utf-8")
    route = respx.get(URL).mock(return_value=httpx.Response(
        200, text=html, headers={"content-type": "text/html; charset=utf-8"}))
    src = make_source(ft)
    res = src.search(Q, 1)
    assert res.error_code == "MALFORMED_RESPONSE" and res.http_attempts == 2 and route.call_count == 2
    assert not list(get_settings().scout_cache_dir.rglob("*.json"))
    # next call goes to the network again (nothing cached)
    route.mock(return_value=ok_json(load("jsearch_in_bangalore.json")))
    res2 = src.search(Q, 1)
    assert res2.ok and not res2.cached


@respx.mock
def test_json_decode_error_malformed(ft):
    respx.get(URL).mock(return_value=httpx.Response(
        200, content=b"{not json", headers={"content-type": "application/json"}))
    res = make_source(ft).search(Q, 1)
    assert res.error_code == "MALFORMED_RESPONSE" and res.http_attempts == 2


@respx.mock
def test_status_not_ok_malformed_no_retry(ft):
    route = respx.get(URL).mock(return_value=ok_json(load("jsearch_error_status.json")))
    res = make_source(ft).search(Q, 1)
    assert res.error_code == "MALFORMED_RESPONSE" and route.call_count == 1


def test_missing_key_auth_failed_without_http(ft, monkeypatch):
    from scout.settings import Settings

    monkeypatch.delenv("RAPIDAPI_KEY", raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)   # ignore any real key in .env
    get_settings.cache_clear()
    with respx.mock(assert_all_called=False) as m:
        route = m.get(URL)
        res = make_source(ft).search(Q, 1)
    assert res.error_code == "AUTH_FAILED" and route.call_count == 0


# ---- cache + throttle -----------------------------------------------------------------
@respx.mock
def test_cache_hit_no_http_and_no_credentials_in_key(ft):
    route = respx.get(URL).mock(return_value=ok_json(load("jsearch_in_bangalore.json")))
    src = make_source(ft)
    first = src.search(Q, 1)
    second = src.search(Q, 1)
    assert route.call_count == 1
    assert second.ok and second.cached and second.http_attempts == 0
    assert len(second.postings) == len(first.postings)
    files = list(get_settings().scout_cache_dir.rglob("*.json"))
    assert len(files) == 1 and "test-key" not in files[0].read_text(encoding="utf-8")
    assert "test-key" not in files[0].name


@respx.mock
def test_cache_ttl_expiry(ft):
    route = respx.get(URL).mock(return_value=ok_json(load("jsearch_in_bangalore.json")))
    src = make_source(ft)
    src.search(Q, 1)
    ft.t += 25 * 3600
    assert not src.search(Q, 1).cached and route.call_count == 2


@respx.mock
def test_cache_disabled(ft, monkeypatch):
    monkeypatch.setenv("SCOUT_CACHE_ENABLED", "false")
    get_settings.cache_clear()
    route = respx.get(URL).mock(return_value=ok_json(load("jsearch_in_bangalore.json")))
    src = make_source(ft)
    src.search(Q, 1)
    src.search(Q, 1)
    assert route.call_count == 2


@respx.mock
def test_throttle_between_requests(ft):
    respx.get(URL).mock(return_value=ok_json(load("jsearch_in_bangalore.json")))
    src = make_source(ft)
    src.search(Q, 1)
    src.search(SourceQuery(title="BI Analyst", country="in"), 1)
    assert ft.sleeps == [1.0]                          # THROTTLE_SECONDS["jsearch"]


def test_protocol_attributes():
    src = JSearchSource()
    assert src.name == "jsearch" and src.snippets_only is False and "in" in src.supported_countries
    assert src.data_source().name.startswith("JSearch")
