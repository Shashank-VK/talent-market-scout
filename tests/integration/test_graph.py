"""Offline integration tests over the compiled graph (PRD §7.2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import FakeSource, ScenarioLLM  # noqa: E402
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langgraph.types import Command  # noqa: E402

from scout import llm  # noqa: E402
from scout.constants import TOOL_MESSAGE_MAX_CHARS  # noqa: E402
from scout.graph import build_graph, run_config  # noqa: E402
from scout.schemas import IntakeParse, PlanDraft, PostingLabel, ResolvedRequest  # noqa: E402
from scout.tools import sources  # noqa: E402


def _install(model: ScenarioLLM, src: FakeSource) -> None:
    llm.set_model_factory(lambda role, node, fb: model)
    sources.set_job_source(src)


def _run(graph, inp, tid="t1"):
    cfg = run_config(tid)
    for _ in graph.stream(inp, cfg, stream_mode=["updates", "custom"]):
        pass
    return graph.get_state(cfg), cfg


def _resume(graph, cfg, payload):
    for _ in graph.stream(Command(resume=payload), cfg, stream_mode=["updates", "custom"]):
        pass
    return graph.get_state(cfg)


def _yes(snap):
    intr = snap.interrupts[0].value
    return {"nonce": intr["nonce"], "action": "answer", "answers": {"q1": intr["questions"][0]["options"][0]}}


def test_it01_clear_request_straight_through():
    model, src = ScenarioLLM(), FakeSource()
    _install(model, src)
    snap, _ = _run(build_graph(), {"user_request": "Data Analyst, Bangalore"})
    v = snap.values
    assert not snap.interrupts
    assert v["execution_status"] in ("completed", "completed_with_warnings")
    brief = v["market_brief"]
    assert brief.hiring_outlook.label in ("Favourable", "Competitive", "Hard to fill")
    assert v["relevant_count"] >= 60
    assert v["broaden_attempts"] == 0
    assert Path(v["export_paths"]["json"]).exists() and Path(v["export_paths"]["md"]).exists()
    json.loads(Path(v["export_paths"]["json"]).read_text(encoding="utf-8"))


def test_it14_it16_real_tool_calls_and_no_leakage():
    model, src = ScenarioLLM(), FakeSource()
    _install(model, src)
    snap, _ = _run(build_graph(), {"user_request": "Data Analyst, Bangalore"})
    v = snap.values
    ai_calls = [m for m in v["messages"] if isinstance(m, AIMessage) and m.tool_calls]
    tool_msgs = [m for m in v["messages"] if isinstance(m, ToolMessage)]
    assert ai_calls and len(tool_msgs) == sum(len(m.tool_calls) for m in ai_calls)  # every tool_use answered
    assert len(src.queries) == v["api_calls_used"] == sum(1 for r in v["fetch_log"] if r.counted)
    assert len(v["raw_postings"]) == sum(r.fetched_count for r in v["fetch_log"])  # IT-15
    snippets = {p.snippet for p in v["raw_postings"]}
    for m in v["messages"]:
        assert len(str(m.content)) <= TOOL_MESSAGE_MAX_CHARS or not isinstance(m, ToolMessage)
        assert not any(s in str(m.content) for s in snippets)


def test_it02_ambiguous_pause_and_resume():
    model = ScenarioLLM(
        intake=IntakeParse(role="Engineer", location="Texas", country="us"),
        resolved=ResolvedRequest(role="Software Engineer", location="Austin, TX", country="us"),
        plan=PlanDraft(title_variants=["Software Engineer"]))
    src = FakeSource(city="Austin", region="Texas", country_code="US")
    _install(model, src)
    g = build_graph()
    snap, cfg = _run(g, {"user_request": "Engineer, Texas"})
    assert snap.interrupts, "expected a clarification pause"
    payload = snap.interrupts[0].value
    assert 1 <= len(payload["questions"]) <= 3
    ids = [q["id"] for q in payload["questions"]]
    answers = {ids[0]: "software"}
    if len(ids) > 1:
        answers[ids[1]] = "Austin"
    snap = _resume(g, cfg, {"nonce": payload["nonce"], "action": "answer", "answers": answers})
    v = snap.values
    assert not snap.interrupts
    assert v["clarification_attempts"] == 1
    assert v["questions_and_answers"]
    assert v["role"] == "Software Engineer"
    assert v["market_brief"].run_notes.questions_and_answers


def test_it02c_pivot_triggers_second_pause_max_two():
    pivot = ResolvedRequest(role="Manager", location="California", country="us")
    model = ScenarioLLM(intake=IntakeParse(role="Engineer", location="Texas", country="us"), resolved=pivot,
                        plan=PlanDraft(title_variants=["Manager"]))
    _install(model, FakeSource(city="Los Angeles", region="California", country_code="US"))
    g = build_graph()
    snap, cfg = _run(g, {"user_request": "Engineer, Texas"})
    p1 = snap.interrupts[0].value
    snap = _resume(g, cfg, {"nonce": p1["nonce"], "action": "answer",
                            "answers": {p1["questions"][0]["id"]: "Actually, Manager in California"}})
    assert snap.interrupts, "pivot should re-ask"
    p2 = snap.interrupts[0].value
    assert p2["nonce"] != p1["nonce"]
    snap = _resume(g, cfg, {"nonce": p2["nonce"], "action": "skip", "answers": {}})
    assert not snap.interrupts
    assert snap.values["clarification_attempts"] == 2


def test_it05_niche_broadens_exactly_twice():
    counts = {1: 4, 2: 5, 3: 6}   # per call, by pass -> 12, 15, 18 relevant
    model = ScenarioLLM(intake=IntakeParse(role="COBOL Developer", location="Manchester", country="gb",
                                           parent_region="North West England"),
                        plan=PlanDraft(title_variants=["COBOL Developer"], alternate_titles=["Mainframe Developer"]))
    src = FakeSource(per_call=lambda q, p: counts[p], city="Manchester", region="North West England",
                     country_code="GB")
    _install(model, src)
    g = build_graph()
    snap, cfg = _run(g, {"user_request": "COBOL Developer, Manchester"})
    assert snap.interrupts and snap.interrupts[0].value["kind"] == "widen_area"   # asks before widening
    snap = _resume(g, cfg, _yes(snap))
    v = snap.values
    assert v["broaden_attempts"] == 2
    assert len(v["search_plans_used"]) == 3
    codes = {w.code for w in v["warnings"]}
    assert "THIN_DATA_RETRIES_EXHAUSTED" in codes
    brief = v["market_brief"]
    assert all(i.confidence != "High" for i in brief.insights)
    pass_msgs = [m for m in v["messages"] if "Plan: {" in str(m.content)]
    assert len(pass_msgs) == 3                     # exactly one pass message per pass
    assert brief.search_scope.widened


def test_it05b_small_town_widens_to_parent_region_not_country():
    model = ScenarioLLM(intake=IntakeParse(role="Data Analyst", location="Hubballi", country="in",
                                           parent_region="Karnataka"))
    src = FakeSource(per_call=lambda q, p: 0 if p < 3 else 8, city="Hubballi", region="Karnataka")
    _install(model, src)
    g = build_graph()
    snap, cfg = _run(g, {"user_request": "Data Analyst, Hubballi"})
    snap = _resume(g, cfg, _yes(snap))
    v = snap.values
    last = v["search_plans_used"][-1]
    assert last.broaden_level == 2 and last.location == "Karnataka"
    assert v["market_brief"].search_scope.widened
    assert "⚠️" in Path(v["export_paths"]["md"]).read_text(encoding="utf-8")


def test_it06_many_postings_batched_send():
    model, src = ScenarioLLM(), FakeSource(per_call=lambda q, p: 30)
    _install(model, src)
    snap, _ = _run(build_graph(), {"user_request": "Data Analyst, Bangalore"})
    v = snap.values
    assert len(v["unique_postings"]) == 90
    assert len(v["batch_results"]) == 90 and v["relevant_count"] == 90
    assert model.calls.count("BatchLabels") == 6    # 90 / 15


def test_it13_zero_relevant_gives_no_data_brief_without_llm_narrative():
    model = ScenarioLLM(label_fn=lambda pid, text: PostingLabel(pid=pid, relevance="irrelevant"))
    _install(model, FakeSource(per_call=lambda q, p: 10))
    g = build_graph()
    snap, cfg = _run(g, {"user_request": "Data Analyst, Bangalore"})
    assert snap.interrupts[0].value["kind"] == "widen_area"
    snap = _resume(g, cfg, _yes(snap))
    v = snap.values
    assert v["market_brief"].hiring_outlook.label == "Hard to fill"
    assert "BriefNarrative" not in model.calls
    assert v["market_brief"].recommendations.recommended_salary_band is None


def test_it13d_auth_failure_ends_failed_without_brief():
    _install(ScenarioLLM(), FakeSource(error_code="AUTH_FAILED"))
    snap, _ = _run(build_graph(), {"user_request": "Data Analyst, Bangalore"})
    v = snap.values
    assert v["execution_status"] == "failed"
    assert not v.get("market_brief")


def test_it13c_not_a_job_stops_cleanly():
    model = ScenarioLLM(intake=IntakeParse(role=None, location=None, not_a_job=True))
    _install(model, FakeSource())
    g = build_graph()
    snap, cfg = _run(g, {"user_request": "what's the weather"})
    if snap.interrupts:
        p = snap.interrupts[0].value
        snap = _resume(g, cfg, {"nonce": p["nonce"], "action": "skip", "answers": {}})
    assert snap.values["execution_status"] in ("stopped_not_a_job", "cancelled")


def test_it21_tool_spam_past_caps_every_tool_use_answered():
    model = ScenarioLLM(calls_per_pass=99,
                        intake=IntakeParse(role="COBOL Developer", location="Manchester", country="gb",
                                           parent_region="North West England"),
                        plan=PlanDraft(title_variants=["COBOL Developer", "Mainframe Developer",
                                                       "COBOL Programmer"]))
    src = FakeSource(per_call=lambda q, p: 3, city="Manchester", region="North West England", country_code="GB")
    _install(model, src)
    snap, _ = _run(build_graph(), {"user_request": "COBOL Developer, Manchester"})
    v = snap.values
    ai = [m for m in v["messages"] if isinstance(m, AIMessage) and m.tool_calls]
    answered = {m.tool_call_id for m in v["messages"] if isinstance(m, ToolMessage)}
    assert all(c["id"] in answered for m in ai for c in m.tool_calls)
    assert len(src.queries) <= 9 and v["api_calls_used"] <= 9


@pytest.mark.parametrize("action", ["cancel"])
def test_it_cancel_at_pause(action):
    model = ScenarioLLM(intake=IntakeParse(role="Engineer", location="Texas", country="us"))
    _install(model, FakeSource())
    g = build_graph()
    snap, cfg = _run(g, {"user_request": "Engineer, Texas"})
    p = snap.interrupts[0].value
    snap = _resume(g, cfg, {"nonce": p["nonce"], "action": action, "answers": {}})
    assert snap.values["execution_status"] == "cancelled"
    assert not snap.values.get("market_brief")


def test_live_fix_broadened_pass_never_resends_same_source_request():
    """Live run 1: JSearch maps 60 and 90 days to the same request, so pass 2 re-fetched pass 1."""
    from scout.tools.jsearch import JSearchSource

    class KeyedSource(FakeSource):
        def request_key(self, q):
            return JSearchSource.request_key(self, q)  # type: ignore[arg-type]

    model = ScenarioLLM(plan=PlanDraft(title_variants=["Data Analyst"], alternate_titles=["MIS Analyst"]))
    src = KeyedSource(per_call=lambda q, p: 12)
    _install(model, src)
    snap, _ = _run(build_graph(), {"user_request": "Data Analyst, Bangalore"})
    sent = [(q.title.lower(), q.where, q.page, "all" if q.max_days_old > 30 else "month") for q in src.queries]
    assert len(sent) == len(set(sent)), sent
    assert any("DUPLICATE_QUERY" in str(m.content) for m in snap.values["messages"] if isinstance(m, ToolMessage))


def test_it05c_declining_to_widen_reports_what_was_found_in_the_area():
    """The area is the user's: if they say no, no wider search runs and the brief covers only that area."""
    model = ScenarioLLM(intake=IntakeParse(role="Data Analyst", location="Hubballi", country="in",
                                           parent_region="Karnataka"))
    src = FakeSource(per_call=lambda q, p: 2, city="Hubballi", region="Karnataka")
    _install(model, src)
    g = build_graph()
    snap, cfg = _run(g, {"user_request": "Data Analyst, Hubballi"})
    intr = snap.interrupts[0].value
    assert intr["kind"] == "widen_area" and "Karnataka" in intr["questions"][0]["text"]
    calls_before = snap.values["api_calls_used"]
    snap = _resume(g, cfg, {"nonce": intr["nonce"], "action": "answer", "answers": {"q1": "No, keep Hubballi only"}})
    v = snap.values
    assert not snap.interrupts and v["execution_status"] in ("completed", "completed_with_warnings")
    assert v["api_calls_used"] == calls_before                      # no further searches
    assert all(pl.location == "Hubballi" for pl in v["search_plans_used"])
    assert not v["market_brief"].search_scope.widened
    assert any(w.code == "AREA_KEPT" for w in v["warnings"])


def test_it06b_more_than_200_postings_all_screened_in_batches():
    """Edge case from the brief: >200 postings. Every one is labelled, 15 per `Send` batch, merged once."""
    model, src = ScenarioLLM(), FakeSource(per_call=lambda q, p: 250)
    _install(model, src)
    snap, _ = _run(build_graph(), {"user_request": "Data Analyst, Bangalore"})
    v = snap.values
    assert len(v["unique_postings"]) >= 250
    n = len(v["unique_postings"])
    assert len(v["batch_results"]) == n and v["screened_count"] == n
    assert model.calls.count("BatchLabels") == -(-n // 15)     # ceil(n / 15): 17 for 250
    assert v["market_brief"].run_notes.funnel.screened == n
    assert v["execution_status"] in ("completed", "completed_with_warnings")


def test_it17_store_remembers_currency_across_runs_and_restarts(tmp_path):
    """Bonus: long-term memory. Run 1 asks for USD; run 2 (a fresh store loaded from the same file,
    as after a restart) gets USD without asking. Explicit text in a request still wins."""
    from scout.store import JsonFileStore

    path = tmp_path / "prefs.json"
    model, src = ScenarioLLM(intake=IntakeParse(role="Data Analyst", location="Bangalore", country="in",
                                                parent_region="Karnataka", currency="USD")), FakeSource()
    _install(model, src)
    snap, _ = _run(build_graph(store=JsonFileStore(path)), {"user_request": "Data Analyst, Bangalore, in USD",
                                                            "user_id": "u1"}, tid="s1")
    assert snap.values["requested_currency"] == "USD"
    assert path.is_file()

    model2 = ScenarioLLM(intake=IntakeParse(role="Data Analyst", location="Bangalore", country="in",
                                            parent_region="Karnataka"))
    _install(model2, FakeSource())
    store2 = JsonFileStore(path)                                   # "restart": reload from disk
    snap2, _ = _run(build_graph(store=store2), {"user_request": "Data Analyst, Bangalore", "user_id": "u1"}, tid="s2")
    assert snap2.values["requested_currency"] == "USD"
    assert snap2.values.get("preferences_applied", {}).get("requested_currency") == "stored"

    _install(ScenarioLLM(intake=IntakeParse(role="Data Analyst", location="Bangalore", country="in")), FakeSource())
    snap3, _ = _run(build_graph(store=JsonFileStore(path)), {"user_request": "Data Analyst, Bangalore",
                                                             "user_id": "someone-else"}, tid="s3")
    assert snap3.values.get("requested_currency") in (None, "")      # preferences are per user


def test_it_gate_off_topic_ends_with_reply_and_no_search():
    from scout.schemas import GateVerdict

    model, src = ScenarioLLM(gate=GateVerdict(kind="off_topic", reason="coding request")), FakeSource()
    _install(model, src)
    snap, _ = _run(build_graph(), {"user_request": "can you code me a calculator?"}, tid="gate1")
    v = snap.values
    assert not snap.interrupts
    assert v["execution_status"] == "stopped_not_a_job"
    assert v["gate_kind"] == "off_topic" and v["assistant_reply"].strip()
    assert any(w.code == "NOT_A_JOB" for w in v["warnings"])
    assert src.queries == [] and "fetch" not in model.calls and "IntakeParse" not in model.calls
    assert model.calls == ["GateVerdict", "GateReply"]
