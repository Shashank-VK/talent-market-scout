"""UT-HITL-01…05 + node-level IT-02 / IT-02b / IT-02c / IT-19 / IT-13b / IT-13c (PRD §4.4, §3.3 B, FR-07…10)."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import ValidationError

from scout.constants import MAX_ANSWER_CHARS, MAX_CLARIFY
from scout.nodes import clarify as clarify_mod
from scout.nodes.assess import R_L1, R_L2, R_T1, Finding, assess_request, build_questions
from scout.nodes.clarify import build_payload, clarify
from scout.nodes.intake import intake
from scout.schemas import (
    ClarificationCheck,
    ClarificationInterrupt,
    ClarificationResume,
    ClarifyingQuestion,
    IntakeParse,
    QAPair,
    RequestEcho,
    ResolvedRequest,
    make_nonce,
)
from scout.state import ScoutState


def q(i: int, code: str = R_T1, default: str = "default") -> ClarifyingQuestion:
    return ClarifyingQuestion(id=f"q{i}", text=f"Question {i}?", reason_code=code, default_assumption=default)


def codes(out: dict) -> list[str]:
    return [w.code for w in out.get("warnings", [])]


# =============================================================================
# UT-HITL-01/02: bounds
# =============================================================================
def test_ut_hitl_01_zero_questions_rejected_by_schema_and_payload():
    with pytest.raises(ValidationError):
        ClarificationCheck(needs_clarification=True, reason="r", questions=[])
    with pytest.raises(ValidationError):
        ClarificationInterrupt(thread_id="t", nonce="n", attempt=1, request_echo=RequestEcho(), questions=[])
    # the node never builds an empty payload: a generic question is used instead
    payload, issues = build_payload({"thread_id": "t", "clarifying_questions": []})
    assert len(payload.questions) == 1 and [i.code for i in issues] == ["QUESTIONS_REBUILT"]


def test_ut_hitl_02_four_questions_rejected_and_cut_to_three():
    with pytest.raises(ValidationError):
        ClarificationCheck(needs_clarification=True, reason="r", questions=[q(1), q(2), q(3), q(3)])
    with pytest.raises(ValidationError):
        ClarificationInterrupt(thread_id="t", nonce="n", attempt=1, request_echo=RequestEcho(),
                               questions=[q(1), q(2), q(3), q(3)])
    payload, issues = build_payload({"thread_id": "t", "clarifying_questions": [q(1), q(2), q(3), q(3)]})
    assert [x.id for x in payload.questions] == ["q1", "q2", "q3"]
    assert [i.code for i in issues] == ["QUESTIONS_TRUNCATED"]
    many = [Finding(c, f"text {c}", "d") for c in ("R-X1_MULTIPLE", "R-X2_CONTRADICTION", R_L1, R_L2, R_T1)]
    assert len(build_questions(many)) == 3


def test_payload_is_pure_and_nonce_deterministic():
    s = {"thread_id": "t-1", "clarification_attempts": 1, "clarifying_questions": [q(1)], "role": "Engineer"}
    a, _ = build_payload(s)
    b, _ = build_payload(s)
    assert a == b and a.nonce == make_nonce("t-1", 1) and a.attempt == 2
    assert a.request_echo.role == "Engineer"


# =============================================================================
# UT-HITL-03…05: resume validation (clarify called with a patched interrupt)
# =============================================================================
def run_clarify(monkeypatch, resume, **state):
    base = {"thread_id": "t", "clarification_attempts": 0, "clarifying_questions": [q(1), q(2, R_L1, "all of Texas")]}
    base.update(state)
    seen = {}

    def fake_interrupt(value):
        seen["payload"] = value
        return resume

    monkeypatch.setattr(clarify_mod, "interrupt", fake_interrupt)
    return clarify(base), seen["payload"]


def test_ut_hitl_03_schema_rejects_unknown_id_and_long_answer():
    with pytest.raises(ValidationError):
        ClarificationResume(nonce="n", action="answer", answers={"q9": "x"})
    with pytest.raises(ValidationError):
        ClarificationResume(nonce="n", action="answer", answers={"q1": "x" * (MAX_ANSWER_CHARS + 1)})


def test_ut_hitl_03b_nonce_mismatch_in_node_is_skip(monkeypatch):
    out, payload = run_clarify(monkeypatch, {"nonce": "stale", "action": "answer", "answers": {"q1": "software"}})
    assert out["clarify_action"] == "skip" and codes(out) == ["INVALID_RESUME"]
    assert all(not qa.answered and qa.default_applied for qa in out["questions_and_answers"])
    assert payload["nonce"] == make_nonce("t", 0)


def test_ut_hitl_04_cancel(monkeypatch):
    out, _ = run_clarify(monkeypatch, {"nonce": make_nonce("t", 0), "action": "cancel"})
    assert out["clarify_action"] == "cancel" and out["execution_status"] == "cancelled"
    assert out["clarification_attempts"] == 1


def test_ut_hitl_04b_valid_answer_partial(monkeypatch):
    out, _ = run_clarify(monkeypatch, {"nonce": make_nonce("t", 0), "action": "answer", "answers": {"q1": "software"}})
    qa1, qa2 = out["questions_and_answers"]
    assert qa1.answered and qa1.answer == "software" and qa1.default_applied is None and qa1.attempt == 1
    assert not qa2.answered and qa2.default_applied == "all of Texas"
    assert out["clarify_action"] == "answer" and out["clarification_attempts"] == 1 and codes(out) == []


@pytest.mark.parametrize("bad", [None, "software", {"bogus": 1}, {"nonce": make_nonce("t", 0), "action": "maybe"},
                                 {"nonce": make_nonce("t", 0), "action": "answer", "answers": {"q3": "x"}}])
def test_ut_hitl_05_invalid_payload_in_node_is_skip(monkeypatch, bad):
    out, _ = run_clarify(monkeypatch, bad)
    assert out["clarify_action"] == "skip" and "INVALID_RESUME" in codes(out)
    assert out["clarification_attempts"] == 1


# =============================================================================
# assess_request after answers (unit level)
# =============================================================================
def after(asked, qas, action="answer", attempts=1, **kw):
    base = dict(user_request="Engineer, Texas", role="Engineer", location="Texas", country="us",
                country_resolution="alias", seniority=None, work_mode=None, not_a_job=False, multiple_roles=False,
                contradictions=[], clarification_attempts=attempts, clarify_action=action,
                clarifying_questions=asked, questions_and_answers=qas, assumptions_made=[],
                confidence_cap="High", execution_status="running")
    base.update(kw)
    return base


ASKED = [ClarifyingQuestion(id="q1", text="Whole of Texas or a city?", reason_code=R_L1,
                            default_assumption="Search all of Texas"),
         ClarifyingQuestion(id="q2", text="Which kind of Engineer?", reason_code=R_T1,
                            default_assumption="Search 'Engineer' as written (all disciplines)")]


def qa(qid, answer, attempt=1):
    return QAPair(question=qid, answer=answer, answered=bool(answer), question_id=qid, attempt=attempt,
                  default_applied=None if answer else "d")


def test_merge_answers_scenario_b(fake_llm):
    fake_llm.responses = [ResolvedRequest(role="Software Engineer", location="Austin, Texas", country="us")]
    out = assess_request(after(ASKED, [qa("q1", "Austin"), qa("q2", "software")]))
    assert out["is_ambiguous"] is False
    assert out["role"] == "Software Engineer" and out["country"] == "us"
    assert out["country_resolution"] == "answer" and out["parent_region"] == "Texas"
    assert out["confidence_cap"] == "High" and out["assumptions_made"] == []
    assert out["pre_answer_role"] == "Engineer" and out["pre_answer_location"] == "Texas"
    # only the request text and answers reach the model
    human = fake_llm.calls[0][-1].content
    assert "<answers>" in human and "software" in human


def test_vague_answers_apply_defaults_and_cap_medium(fake_llm):
    out = assess_request(after(ASKED, [qa("q1", "whatever"), qa("q2", "idk")]))
    assert out["is_ambiguous"] is False and fake_llm.calls == []
    assert out["assumptions_made"] == ["Search all of Texas", "Search 'Engineer' as written (all disciplines)"]
    assert out["confidence_cap"] == "Medium"
    assert out["role"] == "Engineer" and out["location"] == "Texas"


def test_partial_answer_untouched_field_keeps_default_no_nagging(fake_llm):
    fake_llm.responses = [ResolvedRequest(role="Software Engineer", location="Texas", country="us")]
    out = assess_request(after(ASKED, [qa("q1", ""), qa("q2", "software")]))
    assert out["is_ambiguous"] is False            # R-L1 still true for Texas, but its default holds
    assert out["assumptions_made"] == ["Search all of Texas"] and out["confidence_cap"] == "Medium"


def test_pivot_triggers_full_rule_set(fake_llm):
    fake_llm.responses = [ResolvedRequest(role="Manager", location="California", country="us")]
    out = assess_request(after(ASKED, [qa("q1", ""), qa("q2", "Actually, Manager in California")]))
    assert out["is_ambiguous"] is True
    assert out["ambiguity_reasons"] == [R_L1, R_T1]
    assert "California" in out["clarifying_questions"][0].text


def test_pivot_at_cap_applies_defaults_no_third_pause(fake_llm):
    fake_llm.responses = [ResolvedRequest(role="Manager", location="California", country="us")]
    out = assess_request(after(ASKED, [qa("q1", "", 2), qa("q2", "Actually, Manager in California", 2)],
                               attempts=MAX_CLARIFY))
    assert out["is_ambiguous"] is False and "CLARIFY_CAP_REACHED" in codes(out)
    assert "Search all of California" in out["assumptions_made"]
    assert out["confidence_cap"] == "Medium"


def test_merge_failure_uses_answer_verbatim(fake_llm):
    fake_llm.responses = [RuntimeError("down"), RuntimeError("down")]
    out = assess_request(after(ASKED, [qa("q1", "Austin"), qa("q2", "Software")]))
    assert out["role"] == "Software Engineer" and out["location"] == "Austin" and out["country"] == "us"
    assert "MERGE_FAILED" in codes(out)
    assert any(a.startswith("Answer used as written") for a in out["assumptions_made"])


def test_ambiguous_city_skipped_reasks_then_takes_first_option(fake_llm):
    asked = [ClarifyingQuestion(id="q1", text="Which Cambridge?", reason_code=R_L2,
                                default_assumption="Cambridge taken as Cambridge, United Kingdom")]
    s = after(asked, [qa("q1", "")], action="skip", role="Data Analyst", location="Cambridge", country=None)
    out = assess_request(s)
    assert out["is_ambiguous"] is True and out["ambiguity_reasons"] == [R_L2]
    out = assess_request({**s, "clarification_attempts": 2, "questions_and_answers": [qa("q1", "", 2)]})
    assert out["is_ambiguous"] is False and out["country"] == "gb"
    assert out["location"] == "Cambridge, United Kingdom"
    assert "Cambridge taken as Cambridge, United Kingdom" in out["assumptions_made"]


# =============================================================================
# Mini compiled graph: intake -> assess_request -> clarify -> assess_request (InMemorySaver)
# =============================================================================
STOPS = {"cancelled", "stopped_not_a_job", "stopped_unsupported_market", "failed"}


def route_after_assess(s: ScoutState) -> str:
    if s.get("execution_status") in STOPS:
        return END
    if s.get("is_ambiguous") and int(s.get("clarification_attempts") or 0) < MAX_CLARIFY:
        return "clarify"
    return END


def route_after_clarify(s: ScoutState) -> str:
    return END if s.get("clarify_action") == "cancel" else "assess_request"


@pytest.fixture
def graph():
    g = StateGraph(ScoutState)
    g.add_node("intake", intake)
    g.add_node("assess_request", assess_request)
    g.add_node("clarify", clarify)
    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    g.add_conditional_edges("assess_request", route_after_assess, ["clarify", END])
    g.add_conditional_edges("clarify", route_after_clarify, ["assess_request", END])
    return g.compile(checkpointer=InMemorySaver())


def pending(graph, cfg):
    snap = graph.get_state(cfg)
    return snap.interrupts[0].value if snap.interrupts else None


def drive(graph, cfg, first_input, resumes):
    """Run, then resume with each item (a dict or a callable(payload) -> dict). Returns (final values, payloads)."""
    graph.invoke(first_input, cfg)
    payloads = []
    for r in resumes:
        p = pending(graph, cfg)
        if p is None:
            break
        payloads.append(p)
        graph.invoke(Command(resume=r(p) if callable(r) else r), cfg)
    p = pending(graph, cfg)
    if p is not None:
        payloads.append(p)
    return graph.get_state(cfg).values, payloads


def ans(answers):
    return lambda p: {"nonce": p["nonce"], "action": "answer", "answers": answers}


def skip(p):
    return {"nonce": p["nonce"], "action": "skip"}


def test_it_02_engineer_texas_pause_and_resume(graph, fake_llm):
    fake_llm.responses = [IntakeParse(role="Engineer", location="Texas", country="us"),
                          ResolvedRequest(role="Software Engineer", location="Austin, Texas", country="us")]
    cfg = {"configurable": {"thread_id": "th-b"}}
    graph.invoke({"user_request": "Engineer, Texas"}, cfg)
    p = pending(graph, cfg)
    assert p is not None and p["kind"] == "clarification" and p["attempt"] == 1
    assert 1 <= len(p["questions"]) <= 3 and p["thread_id"] == "th-b"
    assert p["nonce"] == make_nonce("th-b", 0)
    graph.invoke(Command(resume={"nonce": p["nonce"], "action": "answer",
                                 "answers": {"q1": "Austin", "q2": "software"}}), cfg)
    v = graph.get_state(cfg).values
    assert pending(graph, cfg) is None
    assert v["role"] == "Software Engineer" and v["country"] == "us"
    assert v["clarification_attempts"] == 1 and v["is_ambiguous"] is False
    assert [x.answer for x in v["questions_and_answers"]] == ["Austin", "software"]


def test_it_02c_pivot_second_pause_never_more_than_two(graph, fake_llm):
    fake_llm.responses = [IntakeParse(role="Engineer", location="Texas", country="us"),
                          ResolvedRequest(role="Manager", location="California", country="us")]
    cfg = {"configurable": {"thread_id": "th-c"}}
    v, payloads = drive(graph, cfg, {"user_request": "Engineer, Texas"},
                        [ans({"q2": "Actually, Manager in California"}), skip, skip, skip])
    assert len(payloads) == 2
    assert [p["attempt"] for p in payloads] == [1, 2]
    assert payloads[1]["nonce"] == make_nonce("th-c", 1) != payloads[0]["nonce"]
    assert {qq["reason_code"] for qq in payloads[1]["questions"]} == {R_L1, R_T1}
    assert "California" in payloads[1]["questions"][0]["text"]
    assert v["clarification_attempts"] == 2 and v["is_ambiguous"] is False
    assert v["role"] == "Manager" and v["location"] == "California"
    assert v["confidence_cap"] == "Medium"
    assert "Search all of California" in v["assumptions_made"]


def test_it_02b_vague_answer_proceeds_after_one_pause(graph, fake_llm):
    fake_llm.responses = [IntakeParse(role="Engineer", location="Texas", country="us")]
    cfg = {"configurable": {"thread_id": "th-v"}}
    v, payloads = drive(graph, cfg, {"user_request": "Engineer, Texas"},
                        [ans({"q1": "whatever", "q2": "idk"}), skip])
    assert len(payloads) == 1 and v["confidence_cap"] == "Medium"
    assert len(v["assumptions_made"]) == 2


def test_it_02b_unresolved_city_at_most_two_pauses(graph, fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Cambridge")]
    cfg = {"configurable": {"thread_id": "th-cam"}}
    v, payloads = drive(graph, cfg, {"user_request": "Data Analyst, Cambridge"}, [skip, skip, skip])
    assert len(payloads) == 2 and v["country"] == "gb"
    assert payloads[0]["questions"][0]["options"] == ["Cambridge, United Kingdom",
                                                      "Cambridge, Massachusetts, United States"]


def test_it_19_invalid_resume_is_skip_no_extra_pause(graph, fake_llm):
    fake_llm.responses = [IntakeParse(role="Engineer", location="Texas", country="us")]
    cfg = {"configurable": {"thread_id": "th-i"}}
    v, payloads = drive(graph, cfg, {"user_request": "Engineer, Texas"}, [{"bogus": 1}, skip])
    assert len(payloads) == 1
    assert "INVALID_RESUME" in [w.code for w in v["warnings"]]
    assert v["clarify_action"] == "skip" and v["is_ambiguous"] is False
    assert "Search all of Texas" in v["assumptions_made"]


def test_cancel_ends_cleanly(graph, fake_llm):
    fake_llm.responses = [IntakeParse(role="Engineer", location="Texas", country="us")]
    cfg = {"configurable": {"thread_id": "th-x"}}
    v, payloads = drive(graph, cfg, {"user_request": "Engineer, Texas"},
                        [lambda p: {"nonce": p["nonce"], "action": "cancel"}])
    assert len(payloads) == 1 and v["execution_status"] == "cancelled"


def test_it_13b_unsupported_market_declined_stops(graph, fake_llm):
    fake_llm.responses = [IntakeParse(role="Recruiter", location="Dubai")]
    cfg = {"configurable": {"thread_id": "th-d"}}
    v, payloads = drive(graph, cfg, {"user_request": "Recruiter, Dubai"}, [skip, skip])
    assert len(payloads) == 1
    assert v["execution_status"] == "stopped_unsupported_market" and v["country"] is None
    msg = next(w.message for w in v["warnings"] if w.code == "UNSUPPORTED_MARKET")
    assert "United Arab Emirates" in msg and "India" in msg and "United Kingdom" in msg


def test_it_13b_unsupported_market_accepts_nearest(graph, fake_llm):
    fake_llm.responses = [IntakeParse(role="Recruiter", location="Dubai"),
                          ResolvedRequest(role="Recruiter", location="United Kingdom", country="gb")]
    cfg = {"configurable": {"thread_id": "th-d2"}}
    v, payloads = drive(graph, cfg, {"user_request": "Recruiter, Dubai"}, [ans({"q1": "United Kingdom"}), skip])
    assert len(payloads) == 1 and v["execution_status"] == "running"
    assert v["country"] == "gb" and v["country_resolution"] == "answer"


def test_it_13c_not_a_job_one_pause_then_stop(graph, fake_llm):
    fake_llm.responses = [IntakeParse(not_a_job=True),
                          ResolvedRequest(role="", unresolved=["not_a_job"])]
    cfg = {"configurable": {"thread_id": "th-j"}}
    v, payloads = drive(graph, cfg, {"user_request": "tell me a joke"}, [ans({"q1": "another joke please"}), skip])
    assert len(payloads) == 1 and v["execution_status"] == "stopped_not_a_job"


def test_it_13c_not_a_job_answered_with_a_job_continues(graph, fake_llm):
    fake_llm.responses = [IntakeParse(not_a_job=True),
                          ResolvedRequest(role="Data Analyst", location="Pune", country="in"),
                          ClarificationCheck(needs_clarification=False)]
    cfg = {"configurable": {"thread_id": "th-j2"}}
    v, payloads = drive(graph, cfg, {"user_request": "tell me a joke"}, [ans({"q1": "Data Analyst in Pune"}), skip])
    assert len(payloads) == 1 and v["execution_status"] == "running"
    assert v["role"] == "Data Analyst" and v["country"] == "in" and v["not_a_job"] is False


def test_clear_request_has_no_pause(graph, fake_llm):
    fake_llm.responses = [IntakeParse(role="Data Analyst", location="Bangalore", country="in"),
                          ClarificationCheck(needs_clarification=False)]
    cfg = {"configurable": {"thread_id": "th-a"}}
    v, payloads = drive(graph, cfg, {"user_request": "Data Analyst, Bangalore"}, [])
    assert payloads == [] and v["is_ambiguous"] is False and v["thread_id"] == "th-a"


def test_empty_request_fails_in_graph_without_llm(graph, fake_llm):
    cfg = {"configurable": {"thread_id": "th-e"}}
    v, payloads = drive(graph, cfg, {"user_request": "  "}, [])
    assert payloads == [] and v["execution_status"] == "failed" and fake_llm.calls == []
