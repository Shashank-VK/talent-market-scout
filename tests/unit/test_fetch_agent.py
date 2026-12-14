"""UT-FA-01/02, fatal-code detection, pass message written once per pass (PRD §4.2 N5)."""

from __future__ import annotations

import json

import pytest
from fakes import FakeLLM, make_factory, tool_call_msg
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

from scout import llm
from scout.constants import CALLS_PER_PASS, FETCH_TURNS_PER_PASS
from scout.nodes import fetch
from scout.nodes.fetch import fetch_agent, make_tool_node
from scout.schemas import FetchRecord, SearchPlan


@tool
def search_jobs(title: str, country: str, where: str | None = None, page: int = 1) -> str:
    """Stub search tool."""
    return "{}"


@pytest.fixture(autouse=True)
def _stub_tools(monkeypatch):
    monkeypatch.setattr(fetch, "_tools", lambda: [search_jobs])


PLAN = SearchPlan(title_variants=["Data Analyst", "BI Analyst"], location="Bangalore", date_range=60,
                  target_postings=60, country="in")


def _state(**kw):
    s = {"role": "Data Analyst", "country": "in", "search_plan": PLAN, "search_attempt": 1,
         "api_calls_used": 0, "api_call_budget": 9, "fetch_turns_this_pass": 0, "messages": [],
         "fetch_log": []}
    s.update(kw)
    return s


def _models(primary, fallback=None):
    models = {("reasoning", "fetch", False): primary}
    if fallback is not None:
        models[("reasoning", "fetch", True)] = fallback
    llm.set_model_factory(make_factory(models))


def _rec(pass_no: int, counted: bool = True, **kw) -> FetchRecord:
    return FetchRecord(**{"pass": pass_no}, query_key=f"k{pass_no}{kw.get('page', 1)}", title="Data Analyst",
                       country="in", counted=counted, ok=True, **kw)


# ---- UT-FA-01: caps --------------------------------------------------------------------------
@pytest.mark.parametrize("over", [
    {"api_calls_used": 9},
    {"fetch_log": [_rec(1, page=i) for i in range(1, CALLS_PER_PASS + 1)]},
    {"fetch_turns_this_pass": FETCH_TURNS_PER_PASS},
])
def test_ut_fa_01_cap_check_before_model_writes_nothing(over):
    model = FakeLLM([], name="never")
    _models(model)
    assert fetch_agent(_state(**over)) == {}
    assert model.calls == []


def test_ut_fa_01b_counted_calls_of_other_passes_dont_count():
    model = FakeLLM([tool_call_msg(title="Data Analyst", country="in")], name="primary")
    _models(model)
    log = [_rec(1, page=i) for i in range(1, 4)] + [_rec(2, counted=False)]
    out = fetch_agent(_state(search_attempt=2, broaden_attempts=1, fetch_log=log, api_calls_used=3,
                             search_plan=PLAN.model_copy(update={"broaden_level": 1})))
    assert out["fetch_turns_this_pass"] == 1
    assert out["messages"][-1].tool_calls


# ---- first turn, pass message ----------------------------------------------------------------
def test_first_turn_writes_system_and_pass_message_then_tool_call():
    model = FakeLLM([tool_call_msg(title="Data Analyst", country="in", where="Bangalore")], name="primary")
    _models(model)
    out = fetch_agent(_state())
    msgs = out["messages"]
    assert isinstance(msgs[0], SystemMessage) and isinstance(msgs[1], HumanMessage)
    assert '"target_postings": 60' in msgs[1].content and "Calls remaining: 9" in msgs[1].content
    assert isinstance(msgs[2], AIMessage) and msgs[2].tool_calls
    assert out["pass_message_written"] == 1 and out["fetch_turns_this_pass"] == 1
    assert out["models_used"] == ["primary"]
    assert model.bind_kwargs == {"parallel_tool_calls": False}
    assert [t.name for t in model.bound_tools] == ["search_jobs"]
    assert len(model.calls[0]) == 2                     # system + pass message sent to the model


def test_pass_message_written_once_per_pass_and_system_once_per_run():
    model = FakeLLM([AIMessage(content="Done: 1 call.")], name="primary")
    _models(model)
    history = [SystemMessage("sys"), HumanMessage("plan"), tool_call_msg(call_id="c1"),
               ToolMessage(json.dumps({"errors": []}), tool_call_id="c1")]
    out = fetch_agent(_state(messages=history, pass_message_written=1, fetch_turns_this_pass=1,
                             models_used=["primary"]))
    assert [type(m) for m in out["messages"]] == [AIMessage]   # no new pass message
    assert "pass_message_written" not in out and "fatal_fetch_error" not in out
    assert "models_used" not in out                             # already recorded

    model2 = FakeLLM([tool_call_msg(call_id="c2")], name="primary")
    _models(model2)
    plan2 = PLAN.model_copy(update={"broaden_level": 1, "title_only": False, "date_range": 90})
    out = fetch_agent(_state(messages=history + out["messages"], pass_message_written=1, search_attempt=2,
                             broaden_attempts=1, search_plan=plan2))
    new = out["messages"]
    assert not any(isinstance(m, SystemMessage) for m in new)
    assert isinstance(new[0], HumanMessage) and new[0].content.startswith("Broadened plan, level 1")
    assert out["pass_message_written"] == 2


# ---- UT-FA-02: no tool call ladder -----------------------------------------------------------
def test_ut_fa_02_no_tool_call_reminder_fallback_then_fatal():
    primary = FakeLLM([AIMessage(content="I think the market is big."), AIMessage(content="Still no.")],
                      name="primary")
    fallback = FakeLLM([AIMessage(content="Nope.")], name="fallback")
    _models(primary, fallback)
    out = fetch_agent(_state())
    assert out["fatal_fetch_error"] == "MODEL_DID_NOT_CALL_TOOL"
    assert out["fetch_turns_this_pass"] == 3               # first + reminder retry + fallback
    reminders = [m for m in out["messages"] if isinstance(m, HumanMessage) and "did not call" in m.content]
    assert len(reminders) == 1
    assert len(primary.calls) == 2 and len(fallback.calls) == 1
    assert out["models_used"] == ["primary", "fallback"]
    assert not out["messages"][-1].tool_calls


def test_ut_fa_02b_reminder_retry_succeeds():
    primary = FakeLLM([AIMessage(content="Hello"), tool_call_msg()], name="primary")
    _models(primary, FakeLLM([], name="fallback"))
    out = fetch_agent(_state())
    assert "fatal_fetch_error" not in out
    assert out["messages"][-1].tool_calls and out["fetch_turns_this_pass"] == 2


def test_ut_fa_02c_fallback_succeeds():
    primary = FakeLLM([AIMessage(content="a"), AIMessage(content="b")], name="primary")
    fallback = FakeLLM([tool_call_msg()], name="fallback")
    _models(primary, fallback)
    out = fetch_agent(_state())
    assert "fatal_fetch_error" not in out and out["messages"][-1].tool_calls


def test_no_tool_call_on_later_turn_is_a_normal_stop():
    _models(FakeLLM([AIMessage(content="Done.")], name="primary"))
    out = fetch_agent(_state(fetch_turns_this_pass=2, pass_message_written=1,
                             messages=[HumanMessage("plan"), tool_call_msg(),
                                       ToolMessage("{}", tool_call_id="call_1")]))
    assert "fatal_fetch_error" not in out and out["fetch_turns_this_pass"] == 3


def test_primary_exception_uses_fallback_then_llm_unavailable():
    _models(FakeLLM([RuntimeError("500")], name="primary"), FakeLLM([tool_call_msg()], name="fallback"))
    out = fetch_agent(_state())
    assert out["messages"][-1].tool_calls and "fatal_fetch_error" not in out

    _models(FakeLLM([RuntimeError("500")], name="primary"), FakeLLM([RuntimeError("500")], name="fallback"))
    out = fetch_agent(_state())
    assert out["fatal_fetch_error"] == "LLM_UNAVAILABLE"
    assert not isinstance(out["messages"][-1], AIMessage)


# ---- fatal detection -------------------------------------------------------------------------
@pytest.mark.parametrize("code", ["AUTH_FAILED", "QUOTA_EXHAUSTED", "RATE_LIMITED"])
def test_fatal_code_in_last_tool_message_stops_without_model(code):
    model = FakeLLM([], name="never")
    _models(model)
    history = [HumanMessage("plan"), tool_call_msg(call_id="c1"),
               ToolMessage(json.dumps({"fetched_count": 0, "errors": [code]}), tool_call_id="c1")]
    out = fetch_agent(_state(messages=history, pass_message_written=1, fetch_turns_this_pass=1))
    assert out["fatal_fetch_error"] == code
    assert "messages" not in out and model.calls == []


def test_non_fatal_codes_and_old_tool_messages_ignored():
    model = FakeLLM([AIMessage(content="Done.")], name="primary")
    _models(model)
    history = [HumanMessage("plan"), tool_call_msg(call_id="c1"),
               ToolMessage(json.dumps({"errors": ["AUTH_FAILED"]}), tool_call_id="c1"),
               AIMessage(content="after"), HumanMessage("Broadened plan"), tool_call_msg(call_id="c2"),
               ToolMessage(json.dumps({"errors": ["NO_MORE_PAGES"]}), tool_call_id="c2"),
               ToolMessage("Error: invalid args", tool_call_id="c3")]
    out = fetch_agent(_state(messages=history, pass_message_written=1, fetch_turns_this_pass=1))
    assert "fatal_fetch_error" not in out and len(model.calls) == 1


def test_existing_fatal_error_returns_nothing():
    assert fetch_agent(_state(fatal_fetch_error="AUTH_FAILED")) == {}


def test_make_tool_node():
    node = make_tool_node()
    assert isinstance(node, ToolNode)
    assert "search_jobs" in node.tools_by_name
