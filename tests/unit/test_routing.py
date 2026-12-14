"""UT-RT-01…05: each routing function over a table of states (PRD §3.2 edge table, §4.3)."""

from __future__ import annotations

import pytest
from fakes import make_label, make_posting, tool_call_msg
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END

from scout.constants import TARGET_POSTINGS
from scout.nodes.screen import dispatch_batches
from scout.routing import (
    fetch_stop_warning,
    route_after_assess,
    route_after_clarify,
    route_after_fetch,
    route_after_fetch_agent,
)
from scout.schemas import salary_signature

assert END == "__end__"


@pytest.mark.parametrize("state,expected", [
    ({"execution_status": "cancelled"}, END),
    ({"execution_status": "stopped_not_a_job", "is_ambiguous": True}, END),
    ({"execution_status": "stopped_unsupported_market"}, END),
    ({"execution_status": "failed"}, END),
    ({"execution_status": "running", "is_ambiguous": True, "clarification_attempts": 0}, "clarify"),
    ({"is_ambiguous": True, "clarification_attempts": 1}, "clarify"),
    ({"is_ambiguous": True, "clarification_attempts": 2}, "plan_search"),
    ({"execution_status": "running", "is_ambiguous": False}, "plan_search"),
    ({}, "plan_search"),
])
def test_ut_rt_01_route_after_assess(state, expected):
    assert route_after_assess(state) == expected


@pytest.mark.parametrize("action,expected", [
    ("cancel", END), ("answer", "assess_request"), ("skip", "assess_request"), (None, "assess_request"),
])
def test_ut_rt_02_route_after_clarify(action, expected):
    assert route_after_clarify({"clarify_action": action}) == expected


@pytest.mark.parametrize("state,expected", [
    ({"messages": [HumanMessage("plan"), tool_call_msg()]}, "tools"),
    ({"messages": [HumanMessage("plan"), AIMessage(content="Done.")]}, "dedupe"),
    ({"messages": [tool_call_msg(), ToolMessage("{}", tool_call_id="call_1")]}, "dedupe"),  # cap: no message
    ({"messages": []}, "dedupe"),
    ({}, "dedupe"),
    ({"messages": [HumanMessage("plan"), AIMessage(content="no")], "fatal_fetch_error": "MODEL_DID_NOT_CALL_TOOL"},
     "dedupe"),
])
def test_ut_rt_03_route_after_fetch_agent(state, expected):
    assert route_after_fetch_agent(state) == expected


def test_ut_rt_04_dispatch_batches_table():
    unique = {p.id: p for p in (make_posting(i) for i in range(3))}
    assert dispatch_batches({"unique_postings": {}}) == "join_batches"
    assert len(dispatch_batches({"unique_postings": unique})) == 1
    done = {i: salary_signature(p) for i, p in unique.items()}
    assert dispatch_batches({"unique_postings": unique, "screened_ids": done}) == "join_batches"
    stale = dict(done, **{"job-0": "None|None|1"})
    [send] = dispatch_batches({"unique_postings": unique, "screened_ids": stale})
    assert list(send.arg.id_map.values()) == ["job-0"] and send.arg.batch_id.endswith("r")


BASE = {"relevant_count": 10, "broaden_attempts": 0, "api_calls_used": 3, "api_call_budget": 9}


@pytest.mark.parametrize("over,expected", [
    ({"execution_status": "failed"}, END),
    ({"relevant_count": TARGET_POSTINGS}, "aggregate"),
    ({"relevant_count": TARGET_POSTINGS + 40, "broaden_attempts": 0}, "aggregate"),
    ({}, "broaden_search"),
    ({"broaden_attempts": 1, "api_calls_used": 6}, "broaden_search"),
    ({"broaden_attempts": 2}, "aggregate"),
    ({"api_calls_used": 9}, "aggregate"),
    ({"fatal_fetch_error": "RATE_LIMITED"}, "aggregate"),
    ({"relevant_count": 0, "broaden_attempts": 2}, "aggregate"),
])
def test_ut_rt_05_route_after_fetch(over, expected):
    assert route_after_fetch({**BASE, **over}) == expected


@pytest.mark.parametrize("over,code", [
    ({"broaden_attempts": 2}, "THIN_DATA_RETRIES_EXHAUSTED"),
    ({"fatal_fetch_error": "QUOTA_EXHAUSTED"}, "FETCH_STOPPED"),
    ({"api_calls_used": 9}, "FETCH_STOPPED"),
    ({}, None),                                   # still broadening
    ({"relevant_count": TARGET_POSTINGS, "broaden_attempts": 2}, None),
    ({"execution_status": "failed", "broaden_attempts": 2}, None),
])
def test_fetch_stop_warning(over, code):
    w = fetch_stop_warning({**BASE, **over})
    assert (w.code if w else None) == code


def test_routing_functions_are_pure():
    state = {**BASE, "broaden_attempts": 2, "batch_results": {"job-1": make_label()}}
    snapshot = dict(state)
    route_after_fetch(state)
    fetch_stop_warning(state)
    assert state == snapshot
