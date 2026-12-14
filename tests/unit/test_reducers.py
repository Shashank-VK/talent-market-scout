"""UT-RED-01…03: reducers and parallel-write safety in tiny compiled graphs (PRD §4.1)."""

from __future__ import annotations

import re

import pytest
from fakes import FakeLLM, make_factory, make_label, make_posting
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from scout import llm
from scout.constants import BATCH_SIZE
from scout.nodes.screen import dispatch_batches, join_batches, screen_batch
from scout.schemas import BatchLabels
from scout.state import ScoutState, merge_by_id


# ---- UT-RED-01 -------------------------------------------------------------------------------
def test_ut_red_01_merge_by_id_idempotent_and_later_wins():
    a = {"job-1": make_label("P01", relevance="irrelevant")}
    b = {"job-1": make_label("P01", relevance="relevant"), "job-2": make_label("P02")}
    assert merge_by_id(merge_by_id(a, b), b) == merge_by_id(a, b)
    assert merge_by_id(a, b)["job-1"].relevance == "relevant"
    assert merge_by_id(b, a)["job-1"].relevance == "irrelevant"
    assert merge_by_id(None, None) == {}
    assert merge_by_id(a, a) == a


# ---- UT-RED-02 -------------------------------------------------------------------------------
def test_ut_red_02_api_calls_used_sums_under_parallel_updates():
    g = StateGraph(ScoutState)
    g.add_node("a", lambda s: {"api_calls_used": 1})
    g.add_node("b", lambda s: {"api_calls_used": 1})
    g.add_node("c", lambda s: {"api_calls_used": 2})
    for n in ("a", "b", "c"):
        g.add_edge(START, n)
        g.add_edge(n, END)
    out = g.compile().invoke({"api_calls_used": 1})
    assert out["api_calls_used"] == 5


def test_ut_red_02b_sum_under_send_fanout():
    g = StateGraph(ScoutState)
    g.add_node("w", lambda arg: {"api_calls_used": 1})
    g.add_conditional_edges(START, lambda s: [Send("w", {"i": i}) for i in range(4)], ["w"])
    g.add_edge("w", END)
    assert g.compile().invoke({"api_calls_used": 0})["api_calls_used"] == 4


# ---- UT-RED-03 -------------------------------------------------------------------------------
def _echo(messages):
    pids = re.findall(r'<posting_data id="(P\d+)">', messages[-1].content)
    return BatchLabels(labels=[make_label(p, relevance="relevant" if int(p[1:]) % 2 else "adjacent")
                               for p in pids])


def _screen_graph():
    g = StateGraph(ScoutState)
    g.add_node("dedupe", lambda s: {})
    g.add_node("screen_batch", screen_batch)
    g.add_node("join_batches", join_batches)
    g.add_edge(START, "dedupe")
    g.add_conditional_edges("dedupe", dispatch_batches, ["screen_batch", "join_batches"])
    g.add_edge("screen_batch", "join_batches")
    g.add_edge("join_batches", END)
    return g.compile(checkpointer=InMemorySaver())


def test_ut_red_03_parallel_send_workers_write_only_reducer_fields():
    n = 2 * BATCH_SIZE + 5
    llm.set_model_factory(make_factory({}, default=FakeLLM([_echo] * 10, name="labeller")))
    unique = {p.id: p for p in (make_posting(f"{i:03d}") for i in range(n))}
    from scout.schemas import FetchRecord

    log = [FetchRecord(**{"pass": 1}, query_key="k", title="t", country="in", counted=True, ok=True)]
    out = _screen_graph().invoke({"unique_postings": unique, "fetch_log": log, "search_attempt": 1,
                                  "role": "Data Analyst", "broaden_attempts": 0, "api_calls_used": 1},
                                 {"max_concurrency": 4, "configurable": {"thread_id": "t1"}})
    assert len(out["batch_results"]) == n and len(out["screened_ids"]) == n
    assert out["screened_count"] == n
    # pids are per batch: P01, P03, ... are relevant in each of the 3 batches
    expected = sum((k % 2) for size in (BATCH_SIZE, BATCH_SIZE, 5) for k in range(1, size + 1))
    assert out["relevant_count"] == expected

    # A second pass over the same postings dispatches nothing (screened_ids) and keeps the counts.
    again = _screen_graph().invoke(out, {"configurable": {"thread_id": "t2"}})
    assert again["screened_count"] == n


def test_ut_red_03b_overwrite_field_from_parallel_workers_raises():
    """Negative control: why screen_batch must not write plain overwrite fields."""
    g = StateGraph(ScoutState)
    g.add_node("w", lambda arg: {"relevant_count": 1})
    g.add_conditional_edges(START, lambda s: [Send("w", {"i": i}) for i in range(2)], ["w"])
    g.add_edge("w", END)
    with pytest.raises(InvalidUpdateError):
        g.compile().invoke({})
