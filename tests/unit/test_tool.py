"""`search_jobs` tool: UT-TOOL-01…14 and UT-RED-04 (PRD §3.4, §4.5, §7.1).

The tool runs inside a one-node graph (`ToolNode`) so InjectedState / InjectedToolCallId and the
reducers behave as in the real graph. A fake `JobSource` is injected unless the test exercises HTTP.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from fakes import FROZEN_NOW, make_posting
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from scout.constants import SNIPPET_MAX_CHARS, TOOL_MESSAGE_MAX_CHARS
from scout.schemas import FetchRecord, Posting, SearchPlan
from scout.settings import get_settings
from scout.state import ScoutState
from scout.tools import http as http_mod
from scout.tools.http import HttpClient
from scout.tools.jsearch import JSearchSource
from scout.tools.search import SearchJobsArgs, search_jobs
from scout.tools.sources import SourceQuery, SourceResult, set_job_source

FIX = Path(__file__).resolve().parents[1] / "fixtures"
URL = "https://jsearch.p.rapidapi.com/search-v2"


class FakeSource:
    name = "jsearch"
    snippets_only = False
    supported_countries = ("in", "us", "gb")

    def __init__(self, result: SourceResult | None = None) -> None:
        self.calls: list[tuple[SourceQuery, int]] = []
        self.result = result

    def search(self, query: SourceQuery, pass_no: int) -> SourceResult:
        self.calls.append((query, pass_no))
        if self.result is not None:
            return self.result
        ps = [make_posting(f"{query.page}-{i}", title=f"Secret Title {i}",
                           snippet=f"UNIQUE-SNIPPET-{query.page}-{i} SQL dashboards") for i in range(30)]
        return SourceResult(ok=True, postings=ps, total=None, has_more_pages=True, http_attempts=1)

    def data_source(self):  # pragma: no cover - not used here
        return None


@pytest.fixture
def fake() -> FakeSource:
    src = FakeSource()
    set_job_source(src)
    return src


def plan(date_range: int = 60) -> SearchPlan:
    return SearchPlan(title_variants=["Data Analyst", "BI Analyst"], location="Bangalore",
                      date_range=date_range, target_postings=60, country="in")


def base_state(**kw: Any) -> dict[str, Any]:
    s: dict[str, Any] = {"country": "in", "search_plan": plan(), "search_attempt": 1,
                         "api_calls_used": 0, "api_call_budget": 9, "fetch_turns_this_pass": 1,
                         "fetch_log": [], "raw_postings": []}
    s.update(kw)
    return s


def call(call_id: str = "call_1", **args: Any) -> dict[str, Any]:
    a = {"title": "Data Analyst", "country": "in", "where": "Bangalore"}
    a.update(args)
    return {"name": "search_jobs", "args": a, "id": call_id, "type": "tool_call"}


def graph(checkpointer: Any = None):
    g = StateGraph(ScoutState)
    g.add_node("tools", ToolNode([search_jobs], handle_tool_errors=True))
    g.add_edge(START, "tools")
    g.add_edge("tools", END)
    return g.compile(checkpointer=checkpointer)


def run(state: dict[str, Any], *calls: dict[str, Any]) -> dict[str, Any]:
    state = dict(state)
    state["messages"] = list(state.get("messages") or []) + [AIMessage(content="", tool_calls=list(calls))]
    return graph().invoke(state)


def tool_msgs(out: dict[str, Any]) -> list[ToolMessage]:
    return [m for m in out["messages"] if isinstance(m, ToolMessage)]


def payload(out: dict[str, Any], i: int = -1) -> dict[str, Any]:
    return json.loads(tool_msgs(out)[i].content)


def rec(page: int = 1, has_more: bool = True, counted: bool = True, ok: bool = True, pass_no: int = 1,
        title: str = "Data Analyst", days: int = 60, where: str | None = "Bangalore") -> FetchRecord:
    from scout.tools.http import query_key

    return FetchRecord(**{"pass": pass_no}, query_key=query_key("in", title, where, page, days, True),
                       title=title, country="in", where=where, page=page, max_days_old=days,
                       counted=counted, ok=ok, has_more_pages=has_more)


def assert_refused(out: dict[str, Any], code: str, fake: FakeSource, call_id: str = "call_1",
                   used: int = 0) -> None:
    msg = tool_msgs(out)[-1]
    assert msg.status == "error" and msg.tool_call_id == call_id and msg.name == "search_jobs"
    assert payload(out)["errors"] == [code]
    assert fake.calls == []
    assert out.get("api_calls_used", 0) == used                       # no budget spent
    last = out["fetch_log"][-1]
    assert last.counted is False and last.error_code == code and last.http_attempts == 0
    assert out.get("raw_postings", []) == []


# ---- UT-TOOL-01 schema bounds ---------------------------------------------------------
def test_ut_tool_01_schema_visible_fields():
    props = search_jobs.tool_call_schema.model_json_schema()["properties"]
    assert set(props) == {"title", "country", "where", "page", "max_days_old", "title_only"}
    assert "job postings" in search_jobs.description and "Adzuna" not in search_jobs.description
    assert search_jobs.args_schema is SearchJobsArgs


@pytest.mark.parametrize("bad", [{"page": 0}, {"page": 6}, {"country": "xx"}, {"where": "x" * 81}])
def test_ut_tool_01_schema_bounds_rejected_by_toolnode(fake, bad):
    out = run(base_state(), call(**bad))
    msg = tool_msgs(out)[-1]
    assert msg.status == "error" and msg.tool_call_id == "call_1"
    assert fake.calls == [] and not out.get("fetch_log") and not out.get("api_calls_used")


@pytest.mark.parametrize("title", ["A", "x" * 61, "see https://evil.test/jobs", "Data\x00Analyst",
                                   "jobs at www.example", "   "])
def test_ut_tool_01_title_rules(fake, title):
    assert_refused(run(base_state(), call(title=title)), "INVALID_TITLE", fake)


def test_ut_tool_01_title_not_in_plan_allowed_with_warning(fake):
    out = run(base_state(), call(title="Reporting Analyst"))
    assert payload(out)["warnings"] == ["TITLE_NOT_IN_PLAN"] and len(fake.calls) == 1
    assert out["fetch_log"][-1].counted is True


# ---- UT-TOOL-02 country lock -------------------------------------------------------------
def test_ut_tool_02_country_mismatch(fake):
    assert_refused(run(base_state(), call(country="us")), "COUNTRY_MISMATCH", fake)


# ---- UT-TOOL-03 window <= plan -------------------------------------------------------------
@pytest.mark.parametrize("days,date_range", [(90, 60), (45, 60), (120, 90)])
def test_ut_tool_03_window_too_wide(fake, days, date_range):
    out = run(base_state(search_plan=plan(date_range)), call(max_days_old=days))
    assert_refused(out, "WINDOW_TOO_WIDE", fake)


def test_ut_tool_03_window_90_after_broaden_ok(fake):
    out = run(base_state(search_plan=plan(90)), call(max_days_old=90))
    assert fake.calls[0][0].max_days_old == 90 and out["api_calls_used"] == 1


# ---- UT-TOOL-04 budget gate ------------------------------------------------------------------
def test_ut_tool_04_run_budget(fake):
    assert_refused(run(base_state(api_calls_used=9), call()), "BUDGET_EXHAUSTED", fake, used=9)


def test_ut_tool_04_pass_limit_from_fetch_log(fake):
    log = [rec(title=t) for t in ("A1", "A2", "A3")] + [rec(title="Old", pass_no=0)]
    out = run(base_state(fetch_log=log, api_calls_used=4), call())
    assert_refused(out, "PASS_LIMIT", fake, used=4)


def test_ut_tool_04_uncounted_records_do_not_use_pass(fake):
    log = [rec(title=t, counted=False, ok=False) for t in ("A1", "A2", "A3")]
    out = run(base_state(fetch_log=log), call())
    assert len(fake.calls) == 1 and out["api_calls_used"] == 1


def test_ut_tool_04_turn_cap(fake):
    assert_refused(run(base_state(fetch_turns_this_pass=5), call()), "TURN_CAP", fake)


def test_a30_index_backstop_counts_earlier_calls_in_same_message(fake):
    # two calls in one AIMessage with 2 pass slots left: both run; with 1 slot left, the 2nd is refused
    out = run(base_state(fetch_log=[rec(title="A1")]), call("c1"), call("c2", title="BI Analyst"))
    assert len(fake.calls) == 2 and out["api_calls_used"] == 2
    set_job_source(f2 := FakeSource())
    out = run(base_state(fetch_log=[rec(title="A1"), rec(title="A2")], api_calls_used=2),
              call("c1"), call("c2", title="BI Analyst"))
    by_id = {m.tool_call_id: m for m in tool_msgs(out)}
    assert by_id["c1"].status == "success" and by_id["c2"].status == "error"
    assert json.loads(by_id["c2"].content)["errors"] == ["PASS_LIMIT"]
    assert len(f2.calls) == 1 and out["api_calls_used"] == 3


# ---- UT-TOOL-05…09 HTTP through the tool (real JSearch adapter, respx) ------------------------
class _T:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


@pytest.fixture
def jsearch():
    http_mod.reset_throttle()
    t = _T()
    client = HttpClient("jsearch", sleep=t.sleep, clock=lambda: t.t, wall=lambda: t.t, rng=lambda: 0.0)
    set_job_source(JSearchSource(http=client, now=lambda: FROZEN_NOW))
    yield t
    http_mod.reset_throttle()


def _body(name: str = "jsearch_in_bangalore.json") -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@respx.mock
def test_ut_tool_05_401_auth_failed_no_retry(jsearch):
    route = respx.get(URL).mock(return_value=httpx.Response(401, json={"message": "bad key"}))
    out = run(base_state(), call())
    r = out["fetch_log"][-1]
    assert route.call_count == 1 and r.error_code == "AUTH_FAILED" and r.http_attempts == 1
    assert r.counted and not r.ok and out["api_calls_used"] == 1
    assert payload(out)["errors"] == ["AUTH_FAILED"] and tool_msgs(out)[-1].status == "error"
    assert out["raw_postings"] == [] and out.get("market_totals", []) == []


@respx.mock
def test_ut_tool_06_429_retry_after(jsearch):
    respx.get(URL).mock(side_effect=[httpx.Response(429, headers={"Retry-After": "4"}),
                                     httpx.Response(200, json=_body())])
    out = run(base_state(), call())
    assert out["fetch_log"][-1].ok and out["fetch_log"][-1].http_attempts == 2 and 4.0 in jsearch.sleeps


@respx.mock
def test_ut_tool_07_5xx_backoff(jsearch):
    respx.get(URL).mock(return_value=httpx.Response(502))
    out = run(base_state(), call())
    r = out["fetch_log"][-1]
    assert r.error_code == "UPSTREAM_ERROR" and r.http_attempts == 3
    assert jsearch.sleeps.count(1.0) >= 1 and 2.0 in jsearch.sleeps


@respx.mock
def test_ut_tool_08_html_malformed_not_cached(jsearch):
    html = (FIX / "html_error.html").read_text(encoding="utf-8")
    route = respx.get(URL).mock(return_value=httpx.Response(200, text=html, headers={"content-type": "text/html"}))
    out = run(base_state(), call())
    assert out["fetch_log"][-1].error_code == "MALFORMED_RESPONSE"
    assert not list(get_settings().scout_cache_dir.rglob("*.json"))
    # a retry of the failed query is not a DUPLICATE_QUERY and reaches the network again
    route.mock(return_value=httpx.Response(200, json=_body()))
    out2 = run(dict(out, messages=[]), call("call_2"))
    assert out2["fetch_log"][-1].ok and not out2["fetch_log"][-1].cached


@respx.mock
def test_ut_tool_09_bad_results_skipped_and_attempts(jsearch):
    respx.get(URL).mock(side_effect=[httpx.Response(500), httpx.Response(200, json=_body())])
    out = run(base_state(), call())
    r = out["fetch_log"][-1]
    assert "SKIPPED_2_BAD_RESULTS" in r.warnings and "SKIPPED_2_BAD_RESULTS" in payload(out)["warnings"]
    assert r.http_attempts == 2 and r.fetched_count == 27 and r.has_more_pages


@respx.mock
def test_cache_hit_still_counts_one(jsearch):
    route = respx.get(URL).mock(return_value=httpx.Response(200, json=_body()))
    out = run(base_state(), call())
    # fresh run state (new thread), same query: served from cache, still one budget unit
    out2 = run(base_state(), call("call_9"))
    assert route.call_count == 1
    r = out2["fetch_log"][-1]
    assert r.cached and r.counted and r.http_attempts == 0 and out2["api_calls_used"] == 1
    assert payload(out2)["cached"] is True and len(out2["raw_postings"]) == len(out["raw_postings"])


# ---- UT-TOOL-10 / 12 compact ToolMessage -----------------------------------------------------
def test_ut_tool_10_12_compact_message(fake):
    prior = [make_posting("1-0"), make_posting("old-x")]
    out = run(base_state(raw_postings=prior), call("tc-42"))
    msg = tool_msgs(out)[-1]
    assert msg.tool_call_id == "tc-42" and msg.name == "search_jobs" and msg.status == "success"
    assert len(msg.content) <= TOOL_MESSAGE_MAX_CHARS
    p = json.loads(msg.content)
    assert set(p) == {"query_used", "fetched_count", "new_ids_in_call", "unique_total_so_far",
                      "source_total_count", "has_more_pages", "calls_remaining",
                      "calls_remaining_this_pass", "cached", "warnings", "errors"}
    assert p["fetched_count"] == 30 and p["new_ids_in_call"] == 29 and p["unique_total_so_far"] == 31
    assert p["source_total_count"] is None and p["has_more_pages"] is True
    assert p["calls_remaining"] == 8 and p["calls_remaining_this_pass"] == 2
    assert p["query_used"] == {"title": "Data Analyst", "country": "in", "where": "Bangalore", "page": 1,
                               "max_days_old": 60, "title_only": True}
    assert "UNIQUE-SNIPPET" not in msg.content and "Secret Title" not in msg.content


def test_compact_message_with_many_warnings_stays_under_cap(fake):
    fake.result = SourceResult(ok=True, postings=[], warnings=[f"SKIPPED_{i}_BAD_RESULTS" for i in range(200)])
    out = run(base_state(), call())
    assert len(tool_msgs(out)[-1].content) <= TOOL_MESSAGE_MAX_CHARS


# ---- UT-TOOL-11 cap answers ----------------------------------------------------------------------
@pytest.mark.parametrize("state_kw,code", [
    ({"api_calls_used": 9}, "BUDGET_EXHAUSTED"),
    ({"fetch_log": [rec(title=t) for t in ("A", "B", "C")], "api_calls_used": 3}, "PASS_LIMIT"),
    ({"fetch_turns_this_pass": 9}, "TURN_CAP"),
])
def test_ut_tool_11_cap_answers(fake, state_kw, code):
    with respx.mock(assert_all_called=False) as m:
        route = m.get(URL)
        out = run(base_state(**state_kw), call("cap-1"))
    assert route.call_count == 0
    msg = tool_msgs(out)[-1]
    assert msg.tool_call_id == "cap-1" and msg.status == "error"
    assert json.loads(msg.content)["errors"] == [code] and fake.calls == []


# ---- UT-TOOL-13 pagination guard ------------------------------------------------------------------
def test_ut_tool_13_page2_without_page1(fake):
    assert_refused(run(base_state(), call(page=2)), "NO_MORE_PAGES", fake)


def test_ut_tool_13_page2_after_no_more(fake):
    assert_refused(run(base_state(fetch_log=[rec(page=1, has_more=False)]), call(page=2)),
                   "NO_MORE_PAGES", fake)


def test_ut_tool_13_page2_after_more(fake):
    out = run(base_state(fetch_log=[rec(page=1, has_more=True)], api_calls_used=1), call(page=2))
    assert fake.calls[0][0].page == 2 and out["api_calls_used"] == 2


def test_ut_tool_13_page2_of_other_query_does_not_count(fake):
    out = run(base_state(fetch_log=[rec(page=1, title="BI Analyst")]), call(page=2))
    assert_refused(out, "NO_MORE_PAGES", fake)


def test_duplicate_query_refused(fake):
    log = [rec(page=1)]
    log[0].fetched_count = 30
    out = run(base_state(fetch_log=log, api_calls_used=1), call(where="  bangalore "))
    assert_refused(out, "DUPLICATE_QUERY", fake, used=1)
    assert payload(out)["fetched_count"] == 30


# ---- UT-TOOL-14 raw -> state ----------------------------------------------------------------------
def test_ut_tool_14_command_raw_postings():
    src = FakeSource()
    set_job_source(src)
    cmd = search_jobs.invoke({"type": "tool_call", "name": "search_jobs", "id": "direct-1",
                              "args": {"title": "Data Analyst", "country": "in", "where": "Bangalore",
                                       "state": base_state()}})
    upd = cmd.update
    assert len(upd["raw_postings"]) == 30 and all(isinstance(p, Posting) for p in upd["raw_postings"])
    assert all(len(p.snippet) <= SNIPPET_MAX_CHARS for p in upd["raw_postings"])
    assert upd["api_calls_used"] == 1 and len(upd["fetch_log"]) == 1 and upd["fetch_log"][0].counted
    assert upd["market_totals"][0].count is None and upd["market_totals"][0].query_key == upd["fetch_log"][0].query_key
    assert upd["messages"][0].tool_call_id == "direct-1"
    assert src.calls[0][1] == 1  # pass_no = search_attempt


def test_failed_call_counts_but_adds_no_postings(fake):
    fake.result = SourceResult(ok=False, http_attempts=3, error_code="UPSTREAM_ERROR")
    out = run(base_state(), call())
    r = out["fetch_log"][-1]
    assert r.counted and not r.ok and r.http_attempts == 3 and out["api_calls_used"] == 1
    assert payload(out)["errors"] == ["UPSTREAM_ERROR"] and payload(out)["has_more_pages"] is False


# ---- UT-RED-04 api_calls_used == counted fetch_log records ---------------------------------------
def test_ut_red_04_counter_matches_counted_records(fake):
    app = graph(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t-red-04"}}
    app.invoke(dict(base_state(), messages=[AIMessage(content="", tool_calls=[call("a")])]), cfg)
    turns = [
        [call("b", title="BI Analyst")],                     # counted
        [call("c", country="us")],                           # refused
        [call("d", page=2)],                                 # counted (page 1 said more)
        [call("e", title="Reporting Analyst"), call("f", title="Insights Analyst")],  # both PASS_LIMIT
    ]
    for tcs in turns:
        app.invoke({"messages": [AIMessage(content="", tool_calls=tcs)]}, cfg)
    st = app.get_state(cfg).values
    counted = [r for r in st["fetch_log"] if r.counted]
    assert st["api_calls_used"] == len(counted)
    assert len(st["fetch_log"]) == 6
    assert sum(1 for m in st["messages"] if isinstance(m, ToolMessage)) == 6
