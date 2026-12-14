"""UT-STATE-01, UT-RED-01/02, contract smoke tests."""

from __future__ import annotations

from fakes import FROZEN_NOW, FakeLLM, make_factory, make_label, make_posting
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel

from scout import llm
from scout.schemas import (
    ClarificationCheck,
    FetchRecord,
    PlanDraft,
    QAPair,
    RunIssue,
    SearchPlan,
    count_sentences,
)
from scout.state import merge_by_id


def test_ut_state_01_roundtrip_serializer():
    state = {
        "role": "Data Analyst",
        "run_timestamp": FROZEN_NOW,
        "raw_postings": [make_posting(1), make_posting(2, salary_min=1.0)],
        "batch_results": {"job-1": make_label("P01")},
        "search_plan": SearchPlan(title_variants=["Data Analyst"], location="Bangalore", date_range=60,
                                  target_postings=60, country="in"),
        "fetch_log": [FetchRecord(**{"pass": 1}, query_key="k", title="t", country="in", counted=True, ok=True)],
        "questions_and_answers": [QAPair(question="q", answer="a", answered=True)],
        "warnings": [RunIssue(code="X", message="y")],
        "messages": [HumanMessage("hi"), AIMessage(content="", tool_calls=[
            {"name": "search_jobs", "args": {"title": "x"}, "id": "c1", "type": "tool_call"}]),
            ToolMessage("{}", tool_call_id="c1")],
    }
    serde = JsonPlusSerializer()
    back = serde.loads_typed(serde.dumps_typed(state))
    assert back["raw_postings"][1].salary_min == 1.0
    assert back["batch_results"]["job-1"].relevance == "relevant"
    assert back["run_timestamp"] == FROZEN_NOW
    assert back["search_plan"].country == "in"
    assert back["messages"][1].tool_calls[0]["id"] == "c1"


def test_ut_red_01_merge_by_id_idempotent_and_later_wins():
    a = {"x": 1, "y": 2}
    assert merge_by_id(merge_by_id({}, a), a) == a
    assert merge_by_id(a, {"y": 3}) == {"x": 1, "y": 3}


def test_clarification_check_bounds():
    import pytest

    with pytest.raises(Exception):
        ClarificationCheck(needs_clarification=True, reason="r", questions=[])


def test_sentence_counter():
    assert count_sentences("Demand is strong in Bengaluru. Pay data is thin.") == 2
    assert count_sentences("Node.js and U.S. roles grew 12.5% this month. Employers compete.") == 2


def test_call_structured_ladder_falls_back():
    primary = FakeLLM([{"bad": 1}, {"bad": 2}], name="primary")
    fb = FakeLLM([PlanDraft(title_variants=["Data Analyst"])], name="fb")
    llm.set_model_factory(make_factory({("reasoning", "*", False): primary, ("reasoning", "*", True): fb}))
    res = llm.call_structured(PlanDraft, [HumanMessage("x")], node="plan")
    assert res.fallback_used and res.value.title_variants == ["Data Analyst"]
    assert len(primary.calls) == 2  # retried once with the error appended
    assert "invalid" in primary.calls[1][-1].content


def test_call_structured_raises_when_all_fail():
    import pytest

    bad = FakeLLM([{"x": 1}] * 3)
    llm.set_model_factory(make_factory({}, default=bad))
    with pytest.raises(llm.StructuredOutputFailed):
        llm.call_structured(PlanDraft, [HumanMessage("x")], node="plan")


class _M(BaseModel):
    a: int
