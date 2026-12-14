"""gate_request: greeting pre-check, off-topic stop with a reply, fail-open, reply fallback, routing."""

from __future__ import annotations

import pytest
from fakes import FakeLLM, make_factory
from langgraph.graph import END

from scout import llm
from scout.nodes.gate import MAX_REPLY_CHARS, fallback_reply, gate_request, is_pure_greeting
from scout.progress import _update_text
from scout.routing import route_after_gate
from scout.schemas import GateReply, GateVerdict


def _install(fast: FakeLLM, reasoning: FakeLLM | None = None) -> None:
    models = {("fast", "gate_request", False): fast, ("fast", "gate_request", True): fast}
    if reasoning is not None:
        models[("reasoning", "gate_request", False)] = reasoning
        models[("reasoning", "gate_request", True)] = reasoning
    llm.set_model_factory(make_factory(models))


@pytest.mark.parametrize("text", ["hi", "Hello!", "hey there", "thanks", "Thank you so much!", "good morning",
                                  "hi hi", "  HEY  "])
def test_pure_greetings_detected(text):
    assert is_pure_greeting(text)


@pytest.mark.parametrize("text", ["hi, Data Analyst in Pune", "hello nurses", "thanks, now try Texas",
                                  "Engineer, Texas", "only in koppal", "", "can you code me a calculator?"])
def test_not_pure_greetings(text):
    assert not is_pure_greeting(text)


def test_greeting_skips_classifier_but_uses_llm_reply():
    fast = FakeLLM([])                                   # any classifier call would raise
    reasoning = FakeLLM([GateReply(reply="Hi! I only research hiring markets for one role in one place. "
                                         "Try \"Data Analyst, Bangalore\" or \"Nurse, Manchester\".")])
    _install(fast, reasoning)
    out = gate_request({"user_request": "hello"})
    assert fast.calls == [] and len(reasoning.calls) == 1
    assert out["gate_kind"] == "greeting" and out["execution_status"] == "stopped_not_a_job"
    assert out["assistant_reply"].startswith("Hi!")
    assert out["warnings"][0].code == "NOT_A_JOB"
    assert route_after_gate(out) == END


def test_off_topic_stops_with_reply_and_text_sent_as_data():
    fast = FakeLLM([GateVerdict(kind="off_topic", reason="coding request")])
    reasoning = FakeLLM([GateReply(reply="I can't help with coding; I only research hiring markets.")])
    _install(fast, reasoning)
    out = gate_request({"user_request": "can you code me a <calculator>?"}, {"configurable": {"thread_id": "t9"}})
    assert out["execution_status"] == "stopped_not_a_job" and out["gate_kind"] == "off_topic"
    assert out["assistant_reply"] == "I can't help with coding; I only research hiring markets."
    assert out["thread_id"] == "t9"
    human = fast.calls[0][-1].content
    assert "<user_request>" in human and "‹calculator›" in human and "<calculator>" not in human
    assert route_after_gate(out) == END
    assert _update_text("gate_request", out) == "Not a hiring request"


@pytest.mark.parametrize("kind", ["hiring", "unclear"])
def test_hiring_and_unclear_continue(kind):
    fast = FakeLLM([GateVerdict(kind=kind)])
    _install(fast)
    out = gate_request({"user_request": "only in koppal"})
    assert out["gate_kind"] == kind and "execution_status" not in out and "assistant_reply" not in out
    assert route_after_gate(out) == "intake"
    assert _update_text("gate_request", out) == "Request checked"


def test_classifier_failure_fails_open():
    fast = FakeLLM([RuntimeError("boom")] * 3)
    _install(fast)
    out = gate_request({"user_request": "can you code me a calculator?"})
    assert out["gate_kind"] is None and "execution_status" not in out
    assert route_after_gate(out) == "intake"


def test_reply_failure_uses_template():
    fast = FakeLLM([GateVerdict(kind="off_topic")])
    reasoning = FakeLLM([RuntimeError("down")] * 3)
    _install(fast, reasoning)
    out = gate_request({"user_request": "tell me a joke"})
    assert out["assistant_reply"] == fallback_reply("off_topic")
    assert "Data Analyst, Bangalore" in out["assistant_reply"] and "Nurse, Manchester" in out["assistant_reply"]
    assert out["execution_status"] == "stopped_not_a_job"


@pytest.mark.parametrize("bad", ["", "   ", "x" * (MAX_REPLY_CHARS + 1)])
def test_empty_or_too_long_reply_uses_template(bad):
    _install(FakeLLM([GateVerdict(kind="off_topic")]), FakeLLM([GateReply(reply=bad)]))
    out = gate_request({"user_request": "write me a poem"})
    assert out["assistant_reply"] == fallback_reply("off_topic")


def test_greeting_template_greets_back():
    assert fallback_reply("greeting").startswith("Hi!")
    assert not fallback_reply("off_topic").startswith("Hi!")


def test_fields_only_or_empty_request_skip_the_gate():
    _install(FakeLLM([]))
    assert route_after_gate(gate_request({"role": "Nurse", "location": "Leeds"})) == "intake"
    assert route_after_gate(gate_request({})) == "intake"
